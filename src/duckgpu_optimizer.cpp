#include "duckgpu_optimizer.hpp"
#include "vulkan_context.hpp"

#include "duckdb/catalog/catalog.hpp"
#include "duckdb/catalog/catalog_entry/table_catalog_entry.hpp"
#include "duckdb/catalog/catalog_entry/table_function_catalog_entry.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/function/table_function.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/main/config.hpp"
#include "duckdb/main/database.hpp"
#include "duckdb/optimizer/optimizer.hpp"
#include "duckdb/optimizer/optimizer_extension.hpp"
#include "duckdb/planner/binder.hpp"
#include "duckdb/parser/qualified_name.hpp"
#include "duckdb/parser/tableref/table_function_ref.hpp"
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/expression/bound_cast_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_comparison_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"
#include "duckdb/planner/operator/logical_aggregate.hpp"
#include "duckdb/planner/operator/logical_comparison_join.hpp"
#include "duckdb/planner/operator/logical_filter.hpp"
#include "duckdb/planner/operator/logical_get.hpp"
#include "duckdb/planner/operator/logical_projection.hpp"

#include <cmath>
#include <cstring>

namespace duckgpu {

using namespace duckdb;

namespace {

struct BindingRemap {
    bool active = false;
    TableIndex old_group_idx;
    TableIndex old_aggr_idx;
    TableIndex new_tbl_idx;
};


static idx_t GetStreamMinRows(ClientContext &context) {
    Value val;
    if (context.TryGetCurrentSetting("duckgpu_stream_min_rows", val) && !val.IsNull()) {
        return static_cast<idx_t>(val.GetValue<uint64_t>());
    }
    return 1000000u;
}

static std::string Lower(const std::string &s) {
    return StringUtil::Lower(s);
}

static bool IsSupportedOp(ExpressionType etype, std::string &op_str) {
    switch (etype) {
        case ExpressionType::COMPARE_GREATERTHAN:
            op_str = "gt";
            return true;
        case ExpressionType::COMPARE_GREATERTHANOREQUALTO:
            op_str = "ge";
            return true;
        case ExpressionType::COMPARE_LESSTHAN:
            op_str = "lt";
            return true;
        case ExpressionType::COMPARE_LESSTHANOREQUALTO:
            op_str = "le";
            return true;
        case ExpressionType::COMPARE_EQUAL:
            op_str = "eq";
            return true;
        default:
            return false;
    }
}

static const Expression *UnwrapCast(const Expression *cur) {
    while (cur && cur->GetExpressionType() == ExpressionType::OPERATOR_CAST) {
        const Expression *next = nullptr;
        ExpressionIterator::EnumerateChildren(*cur, [&](const Expression &child) {
            if (!next) {
                next = &child;
            }
        });
        if (!next) {
            break;
        }
        cur = next;
    }
    return cur;
}

static bool ExtractConstantValue(const Expression &expr, Value &out_val) {
    const Expression *cur = UnwrapCast(&expr);
    if (!cur || cur->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
        return false;
    }
    const auto &v = cur->Cast<BoundConstantExpression>().GetValue();
    if (v.IsNull()) {
        return false;
    }
    out_val = v;
    return true;
}

static bool ExtractColumnBinding(const Expression &expr, ColumnBinding &out_binding) {
    const Expression *cur = UnwrapCast(&expr);
    if (!cur || cur->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) {
        return false;
    }
    out_binding = cur->Cast<BoundColumnRefExpression>().Binding();
    return true;
}

// LogicalProjection 체인을 타고 내려가 최종 LogicalGet의 실제 컬럼명/타입을 해석
static bool ResolveColumnToBaseTable(ClientContext &context,
                                     LogicalOperator *op,
                                     ColumnBinding binding,
                                     std::string &out_table_name,
                                     std::string &out_col_name,
                                     LogicalType &out_col_type,
                                     idx_t &out_approx_rows) {
    LogicalOperator *cur = op;
    while (cur) {
        if (cur->type == LogicalOperatorType::LOGICAL_PROJECTION) {
            auto &proj = cur->Cast<LogicalProjection>();
            if (binding.table_index == proj.table_index) {
                if (binding.column_index >= proj.expressions.size()) {
                    return false;
                }
                if (!ExtractColumnBinding(*proj.expressions[binding.column_index], binding)) {
                    return false;
                }
            }
            cur = cur->children.empty() ? nullptr : cur->children[0].get();
            continue;
        }
        if (cur->type == LogicalOperatorType::LOGICAL_FILTER) {
            cur = cur->children.empty() ? nullptr : cur->children[0].get();
            continue;
        }
        if (cur->type == LogicalOperatorType::LOGICAL_GET) {
            auto &get = cur->Cast<LogicalGet>();
            auto tbl_entry = get.GetTable();
            if (!tbl_entry || binding.table_index != get.table_index) {
                return false;
            }
            const auto &col_ids = get.GetColumnIds();
            idx_t phys_idx = binding.column_index;
            if (!col_ids.empty()) {
                if (binding.column_index >= col_ids.size()) {
                    return false;
                }
                phys_idx = col_ids[binding.column_index].GetPrimaryIndex();
            }
            if (phys_idx >= get.names.size() || phys_idx >= get.returned_types.size()) {
                return false;
            }
            out_table_name = std::string(tbl_entry->name);
            out_col_name = std::string(get.names[phys_idx]);
            out_col_type = get.returned_types[phys_idx];
            out_approx_rows = get.EstimateCardinality(context);
            return true;
        }
        return false;
    }
    return false;
}

static unique_ptr<LogicalOperator> MakeTableFnGet(OptimizerExtensionInput &input,
                                                  const std::string &fn_name,
                                                  const vector<Value> &args,
                                                  TableIndex out_table_index,
                                                  const vector<LogicalType> &expected_types) {
    auto &context = input.context;
    const idx_t num_out_cols = expected_types.size();
    QualifiedName qname(Identifier(SYSTEM_CATALOG), Identifier(DEFAULT_SCHEMA), Identifier(fn_name));
    auto entry = Catalog::GetEntry<TableFunctionCatalogEntry>(
        context, qname, OnEntryNotFound::RETURN_NULL);
    if (!entry) {
        return nullptr;
    }

    vector<Value> mut_args = args;
    vector<LogicalType> arg_types;
    arg_types.reserve(mut_args.size());
    for (const auto &v : mut_args) {
        arg_types.push_back(v.type());
    }
    auto tf_ptr = entry->functions.GetFunctionByArguments(context, arg_types);
    if (!tf_ptr) {
        return nullptr;
    }
    TableFunction tf = *tf_ptr;

    named_argument_map_t named_params;
    vector<LogicalType> input_table_types;
    vector<Identifier> input_table_names;
    BoundTableFunction bound_tf(tf);
    TableFunctionRef ref;
    TableFunctionBindInput bind_input(mut_args, named_params, input_table_types, input_table_names,
                                      nullptr, nullptr, bound_tf, ref, nullptr);

    vector<LogicalType> ret_types;
    vector<Identifier> ret_names;
    auto bind_data = tf.bind(context, bind_input, ret_types, ret_names);
    if (!bind_data || ret_types.size() < num_out_cols) {
        return nullptr;
    }

    bool needs_cast = false;
    for (idx_t i = 0; i < num_out_cols; ++i) {
        if (ret_types[i] != expected_types[i]) {
            needs_cast = true;
            break;
        }
    }
    if (!needs_cast) {
        auto get_op = make_uniq<LogicalGet>(out_table_index, std::move(bound_tf), std::move(bind_data), ret_types, ret_names);
        for (idx_t i = 0; i < num_out_cols; ++i) {
            get_op->AddColumnId(i);
        }
        return std::move(get_op);
    }
    const TableIndex get_idx = input.optimizer.binder.GenerateTableIndex();
    auto get_op = make_uniq<LogicalGet>(get_idx, std::move(bound_tf), std::move(bind_data), ret_types, ret_names);
    vector<unique_ptr<Expression>> proj_exprs;
    proj_exprs.reserve(num_out_cols);
    for (idx_t i = 0; i < num_out_cols; ++i) {
        get_op->AddColumnId(i);
        unique_ptr<Expression> col_ref = make_uniq<BoundColumnRefExpression>(
            ret_types[i], ColumnBinding(get_idx, ProjectionIndex(i)));
        if (ret_types[i] != expected_types[i]) {
            col_ref = BoundCastExpression::AddCastToType(context, std::move(col_ref), expected_types[i]);
        }
        proj_exprs.push_back(std::move(col_ref));
    }
    auto proj = make_uniq<LogicalProjection>(out_table_index, std::move(proj_exprs));
    proj->children.push_back(std::move(get_op));
    return std::move(proj);
}

static void RemapBindingsInExpr(Expression &expr, const BindingRemap &remap) {
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
        auto &ref = expr.Cast<BoundColumnRefExpression>();
        auto &b = ref.BindingMutable();
        if (b.table_index == remap.old_group_idx && b.column_index == 0) {
            b.table_index = remap.new_tbl_idx;
            b.column_index = ProjectionIndex(0);
        } else if (b.table_index == remap.old_aggr_idx) {
            b.table_index = remap.new_tbl_idx;
            b.column_index = ProjectionIndex(b.column_index + 1);
        }
    }
    ExpressionIterator::EnumerateChildren(expr, [&](Expression &child) {
        RemapBindingsInExpr(child, remap);
    });
}

static void RemapBindingsInOperator(LogicalOperator &op, const BindingRemap &remap) {
    for (auto &expr : op.expressions) {
        if (expr) {
            RemapBindingsInExpr(*expr, remap);
        }
    }
}

// 1) SELECT SUM(col) [, COUNT(*)] FROM tbl WHERE col <op> const
static unique_ptr<LogicalOperator> TryRewriteFilterSum(OptimizerExtensionInput &input,
                                                       LogicalAggregate &aggr,
                                                       bool auto_stream) {
    auto &context = input.context;
    if (!aggr.groups.empty() || aggr.expressions.empty() || aggr.expressions.size() > 2) {
        return nullptr;
    }
    if (aggr.children.size() != 1) {
        return nullptr;
    }

    // Aggregate -> (optional Projection) -> LogicalFilter -> ... -> LogicalGet
    LogicalOperator *flt_node = aggr.children[0].get();
    while (flt_node && flt_node->type == LogicalOperatorType::LOGICAL_PROJECTION) {
        flt_node = flt_node->children.empty() ? nullptr : flt_node->children[0].get();
    }
    if (!flt_node || flt_node->type != LogicalOperatorType::LOGICAL_FILTER) {
        return nullptr;
    }
    auto &flt = flt_node->Cast<LogicalFilter>();
    if (flt.expressions.size() != 1 || flt.children.size() != 1) {
        return nullptr;
    }

    const auto &cmp_expr = *flt.expressions[0];
    std::string op_str;
    if (!IsSupportedOp(cmp_expr.GetExpressionType(), op_str)) {
        return nullptr;
    }
    if (cmp_expr.GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) {
        return nullptr;
    }
    const auto &cmp_fn = cmp_expr.Cast<BoundFunctionExpression>();

    ColumnBinding flt_binding;
    Value thresh_val;
    if (!ExtractColumnBinding(BoundComparisonExpression::Left(cmp_fn), flt_binding) ||
        !ExtractConstantValue(BoundComparisonExpression::Right(cmp_fn), thresh_val)) {
        return nullptr;
    }

    std::string flt_tbl, flt_col;
    LogicalType flt_type;
    idx_t approx_rows = 0;
    if (!ResolveColumnToBaseTable(context, flt.children[0].get(), flt_binding,
                                  flt_tbl, flt_col, flt_type, approx_rows)) {
        return nullptr;
    }

    for (idx_t i = 0; i < aggr.expressions.size(); ++i) {
        const auto &agg_expr = aggr.expressions[i];
        if (agg_expr->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) {
            return nullptr;
        }
        const auto &b_agg = agg_expr->Cast<BoundAggregateExpression>();
        const std::string repr = Lower(b_agg.ToString());
        if (i == 0) {
            if (!StringUtil::StartsWith(repr, "sum(") && !StringUtil::StartsWith(repr, "fsum(")) {
                return nullptr;
            }
            ColumnBinding sum_binding;
            if (b_agg.GetChildren().size() != 1 ||
                !ExtractColumnBinding(*b_agg.GetChildren()[0], sum_binding)) {
                return nullptr;
            }
            std::string sum_tbl, sum_col;
            LogicalType sum_type;
            idx_t sum_rows = 0;
            if (!ResolveColumnToBaseTable(context, aggr.children[0].get(), sum_binding,
                                          sum_tbl, sum_col, sum_type, sum_rows)) {
                return nullptr;
            }
            if (Lower(sum_tbl) != Lower(flt_tbl) || Lower(sum_col) != Lower(flt_col)) {
                return nullptr;
            }
        } else {
            if (!StringUtil::StartsWith(repr, "count_star(") && !StringUtil::StartsWith(repr, "count(")) {
                return nullptr;
            }
        }
    }

    auto &vk = VulkanContext::Get();
    if (const auto *pt = vk.FindPinnedTable(flt_tbl)) {
        auto col_it = pt->columns.find(Lower(flt_col));
        if (col_it != pt->columns.end() && pt->row_count >= 100000u) {
            vector<Value> args = {
                Value(pt->name),
                Value(flt_col),
                Value(op_str),
                Value::DOUBLE(thresh_val.GetValue<double>())
            };
            vector<LogicalType> exp_types;
            for (const auto &e : aggr.expressions) exp_types.push_back(e->GetReturnType());
            return MakeTableFnGet(input, "duckgpu_filter_sum", args,
                                  aggr.aggregate_index, exp_types);
        }
    }

    if (auto_stream && !flt_tbl.empty() && approx_rows >= GetStreamMinRows(context) &&
        flt_type.id() == LogicalTypeId::DOUBLE) {
        vector<Value> args = {
            Value(flt_tbl),
            Value(flt_col),
            Value(op_str),
            Value::DOUBLE(thresh_val.GetValue<double>())
        };
        vector<LogicalType> exp_types;
        for (const auto &e : aggr.expressions) exp_types.push_back(e->GetReturnType());
        return MakeTableFnGet(input, "duckgpu_stream_filter_sum", args,
                              aggr.aggregate_index, exp_types);
    }

    return nullptr;
}

// 2) SELECT k, SUM(v) [, COUNT(*)] FROM tbl GROUP BY k
static unique_ptr<LogicalOperator> TryRewriteGroupBy(OptimizerExtensionInput &input,
                                                     LogicalAggregate &aggr,
                                                     BindingRemap &out_remap) {
    auto &context = input.context;
    if (aggr.groups.size() != 1 || aggr.expressions.empty() || aggr.expressions.size() > 5) {
        return nullptr;
    }
    if (aggr.children.size() != 1) {
        return nullptr;
    }

    ColumnBinding key_binding;
    if (!ExtractColumnBinding(*aggr.groups[0], key_binding)) {
        return nullptr;
    }

    std::string k_tbl, k_col;
    LogicalType k_type;
    idx_t k_rows = 0;
    if (!ResolveColumnToBaseTable(context, aggr.children[0].get(), key_binding,
                                  k_tbl, k_col, k_type, k_rows)) {
        return nullptr;
    }

    enum class AggKind : uint8_t { KEY, SUM, CNT, MIN, MAX, AVG };
    std::string v_tbl, v_col;
    LogicalType v_type;
    idx_t v_rows = 0;
    bool has_minmax = false;
    vector<AggKind> kinds = {AggKind::KEY};

    for (idx_t i = 0; i < aggr.expressions.size(); ++i) {
        const auto &agg_expr = aggr.expressions[i];
        if (agg_expr->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) {
            return nullptr;
        }
        const auto &b_agg = agg_expr->Cast<BoundAggregateExpression>();
        const std::string repr = Lower(b_agg.ToString());

        const bool is_sum = StringUtil::StartsWith(repr, "sum(") || StringUtil::StartsWith(repr, "fsum(");
        const bool is_avg = StringUtil::StartsWith(repr, "avg(");
        const bool is_min = StringUtil::StartsWith(repr, "min(");
        const bool is_max = StringUtil::StartsWith(repr, "max(");
        const bool is_cnt = StringUtil::StartsWith(repr, "count_star(") || StringUtil::StartsWith(repr, "count(");

        if (is_sum || is_avg || is_min || is_max) {
            ColumnBinding val_binding;
            if (b_agg.GetChildren().size() != 1 ||
                !ExtractColumnBinding(*b_agg.GetChildren()[0], val_binding)) {
                return nullptr;
            }
            std::string cur_tbl, cur_col;
            LogicalType cur_type;
            idx_t cur_rows = 0;
            if (!ResolveColumnToBaseTable(context, aggr.children[0].get(), val_binding,
                                          cur_tbl, cur_col, cur_type, cur_rows)) {
                return nullptr;
            }
            if (Lower(cur_tbl) != Lower(k_tbl)) {
                return nullptr;
            }
            if (v_col.empty()) {
                v_tbl = cur_tbl;
                v_col = cur_col;
                v_type = cur_type;
                v_rows = cur_rows;
            } else if (Lower(v_col) != Lower(cur_col)) {
                return nullptr;
            }
            if (is_min) { has_minmax = true; kinds.push_back(AggKind::MIN); }
            else if (is_max) { has_minmax = true; kinds.push_back(AggKind::MAX); }
            else if (is_avg) { kinds.push_back(AggKind::AVG); }
            else { kinds.push_back(AggKind::SUM); }
        } else if (is_cnt) {
            kinds.push_back(AggKind::CNT);
        } else {
            return nullptr;
        }
    }

    if (v_col.empty()) {
        return nullptr;
    }

    auto &vk = VulkanContext::Get();
    if (const auto *pt = vk.FindPinnedTable(k_tbl)) {
        auto kit = pt->columns.find(Lower(k_col));
        auto vit = pt->columns.find(Lower(v_col));
        if (kit != pt->columns.end() && vit != pt->columns.end() && pt->row_count >= 500000u) {
            const bool is_fast32 = (kit->second.dtype == ColumnDType::UINT32 &&
                                    vit->second.dtype == ColumnDType::FLOAT32);

            if (!is_fast32 && pt->row_count < 2000000u) {
                return nullptr;
            }

            vector<Value> args = {Value(pt->name), Value(k_col), Value(v_col)};
            LogicalType key_sql_type = (kit->second.dtype == ColumnDType::INT64) ? LogicalType::BIGINT
                                     : (kit->second.dtype == ColumnDType::INT32) ? LogicalType::INTEGER
                                                                                 : LogicalType::UINTEGER;
            vector<LogicalType> full_types;
            std::string fn_name;
            if (has_minmax) {
                fn_name = "duckgpu_groupby_multi";
                LogicalType val_sql_type = (vit->second.dtype == ColumnDType::FLOAT64)
                                               ? LogicalType::DOUBLE
                                               : LogicalType::FLOAT;
                full_types = {key_sql_type, LogicalType::DOUBLE, LogicalType::UBIGINT,
                              val_sql_type, val_sql_type, LogicalType::DOUBLE};
            } else {
                fn_name = "duckgpu_groupby";
                full_types = {key_sql_type, LogicalType::DOUBLE, LogicalType::UBIGINT, LogicalType::DOUBLE};
            }

            const TableIndex inner_tbl_idx = input.optimizer.binder.GenerateTableIndex();
            auto gpu_get = MakeTableFnGet(input, fn_name, args, inner_tbl_idx, full_types);
            if (!gpu_get) {
                return nullptr;
            }

            vector<LogicalType> exp_types;
            exp_types.push_back(aggr.groups[0]->GetReturnType());
            for (const auto &e : aggr.expressions) {
                exp_types.push_back(e->GetReturnType());
            }

            vector<unique_ptr<Expression>> proj_exprs;
            proj_exprs.reserve(kinds.size());
            for (idx_t i = 0; i < kinds.size(); ++i) {
                idx_t sc = 0;
                switch (kinds[i]) {
                case AggKind::KEY: sc = 0u; break;
                case AggKind::SUM: sc = 1u; break;
                case AggKind::CNT: sc = 2u; break;
                case AggKind::MIN: sc = 3u; break;
                case AggKind::MAX: sc = 4u; break;
                case AggKind::AVG: sc = has_minmax ? 5u : 3u; break;
                }
                unique_ptr<Expression> col_ref = make_uniq<BoundColumnRefExpression>(
                    full_types[sc], ColumnBinding(inner_tbl_idx, ProjectionIndex(sc)));
                if (full_types[sc] != exp_types[i]) {
                    col_ref = BoundCastExpression::AddCastToType(context, std::move(col_ref), exp_types[i]);
                }
                proj_exprs.push_back(std::move(col_ref));
            }

            auto proj = make_uniq<LogicalProjection>(aggr.aggregate_index, std::move(proj_exprs));
            proj->children.push_back(std::move(gpu_get));

            out_remap.active = true;
            out_remap.old_group_idx = aggr.group_index;
            out_remap.old_aggr_idx = aggr.aggregate_index;
            out_remap.new_tbl_idx = aggr.aggregate_index;
            return proj;
        }
    }
    return nullptr;
}


static bool ResolveBindingThroughProjections(LogicalOperator *op,
                                             LogicalOperator *stop_at,
                                             ColumnBinding &binding) {
    LogicalOperator *cur = op;
    while (cur && cur != stop_at) {
        if (cur->type == LogicalOperatorType::LOGICAL_PROJECTION) {
            auto &proj = cur->Cast<LogicalProjection>();
            if (binding.table_index == proj.table_index) {
                if (binding.column_index >= proj.expressions.size()) {
                    return false;
                }
                if (!ExtractColumnBinding(*proj.expressions[binding.column_index], binding)) {
                    return false;
                }
            }
            cur = cur->children.empty() ? nullptr : cur->children[0].get();
            continue;
        }
        return false;
    }
    return cur == stop_at;
}

static bool ResolveJoinSideColumn(ClientContext &context,
                                  LogicalComparisonJoin &join,
                                  ColumnBinding binding,
                                  std::string &out_tbl,
                                  std::string &out_col,
                                  LogicalType &out_type,
                                  idx_t &out_rows) {
    if (ResolveColumnToBaseTable(context, join.children[0].get(), binding,
                                 out_tbl, out_col, out_type, out_rows)) {
        return true;
    }
    return ResolveColumnToBaseTable(context, join.children[1].get(), binding,
                                    out_tbl, out_col, out_type, out_rows);
}

// 3) SELECT SUM(f.fv * d.dv) [, COUNT(*)] FROM f INNER JOIN d ON f.fk = d.dk
static unique_ptr<LogicalOperator> TryRewriteHashJoin(OptimizerExtensionInput &input,
                                                      LogicalAggregate &aggr) {
    auto &context = input.context;
    if (!aggr.groups.empty() || aggr.expressions.empty() || aggr.expressions.size() > 2) {
        return nullptr;
    }
    if (aggr.children.size() != 1) {
        return nullptr;
    }

    // Aggregate -> (optional Projection...) -> LogicalComparisonJoin (INNER)
    LogicalOperator *join_node = aggr.children[0].get();
    while (join_node && join_node->type == LogicalOperatorType::LOGICAL_PROJECTION) {
        join_node = join_node->children.empty() ? nullptr : join_node->children[0].get();
    }
    if (!join_node || join_node->type != LogicalOperatorType::LOGICAL_COMPARISON_JOIN) {
        return nullptr;
    }
    auto &join = join_node->Cast<LogicalComparisonJoin>();
    if (join.join_type != JoinType::INNER || join.conditions.size() != 1 || join.children.size() != 2) {
        return nullptr;
    }

    const auto &cond = join.conditions[0];
    if (cond.GetComparisonType() != ExpressionType::COMPARE_EQUAL) {
        return nullptr;
    }

    ColumnBinding lhs_key_b, rhs_key_b;
    if (!ExtractColumnBinding(cond.GetLHS(), lhs_key_b) ||
        !ExtractColumnBinding(cond.GetRHS(), rhs_key_b)) {
        return nullptr;
    }

    std::string k0_tbl, k0_col, k1_tbl, k1_col;
    LogicalType k0_type, k1_type;
    idx_t k0_rows = 0, k1_rows = 0;
    if (!ResolveColumnToBaseTable(context, join.children[0].get(), lhs_key_b,
                                  k0_tbl, k0_col, k0_type, k0_rows) ||
        !ResolveColumnToBaseTable(context, join.children[1].get(), rhs_key_b,
                                  k1_tbl, k1_col, k1_type, k1_rows)) {
        return nullptr;
    }

    // 집계 표현식 검증: [0] = SUM(v0 * v1), [1](선택) = COUNT(*)
    std::string v0_col, v1_col;
    for (idx_t i = 0; i < aggr.expressions.size(); ++i) {
        const auto &agg_expr = aggr.expressions[i];
        if (agg_expr->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) {
            return nullptr;
        }
        const auto &b_agg = agg_expr->Cast<BoundAggregateExpression>();
        const std::string repr = Lower(b_agg.ToString());
        if (i == 0) {
            if (!StringUtil::StartsWith(repr, "sum(") && !StringUtil::StartsWith(repr, "fsum(")) {
                return nullptr;
            }
            if (b_agg.GetChildren().size() != 1) {
                return nullptr;
            }
            const Expression *mul_expr = UnwrapCast(b_agg.GetChildren()[0].get());
            if (!mul_expr || mul_expr->GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) {
                return nullptr;
            }
            // 곱셈 표현식 여부 확인 ("*" 연산자)
            const std::string mul_str = mul_expr->ToString();
            if (mul_str.find('*') == std::string::npos) {
                return nullptr;
            }
            std::vector<const Expression *> mul_args;
            ExpressionIterator::EnumerateChildren(*mul_expr, [&](const Expression &ch) {
                mul_args.push_back(&ch);
            });
            if (mul_args.size() != 2) {
                return nullptr;
            }
            ColumnBinding mb0, mb1;
            if (!ExtractColumnBinding(*mul_args[0], mb0) ||
                !ExtractColumnBinding(*mul_args[1], mb1)) {
                return nullptr;
            }
            if (!ResolveBindingThroughProjections(aggr.children[0].get(), join_node, mb0) ||
                !ResolveBindingThroughProjections(aggr.children[0].get(), join_node, mb1)) {
                return nullptr;
            }
            std::string mt0, mc0, mt1, mc1;
            LogicalType mtype0, mtype1;
            idx_t mrows0 = 0, mrows1 = 0;
            if (!ResolveJoinSideColumn(context, join, mb0, mt0, mc0, mtype0, mrows0) ||
                !ResolveJoinSideColumn(context, join, mb1, mt1, mc1, mtype1, mrows1)) {
                return nullptr;
            }
            if (Lower(mt0) == Lower(k0_tbl) && Lower(mt1) == Lower(k1_tbl)) {
                v0_col = mc0;
                v1_col = mc1;
            } else if (Lower(mt0) == Lower(k1_tbl) && Lower(mt1) == Lower(k0_tbl)) {
                v0_col = mc1;
                v1_col = mc0;
            } else {
                return nullptr;
            }
        } else {
            if (!StringUtil::StartsWith(repr, "count_star(") && !StringUtil::StartsWith(repr, "count(")) {
                return nullptr;
            }
        }
    }

    auto &vk = VulkanContext::Get();
    const auto *pt0 = vk.FindPinnedTable(k0_tbl);
    const auto *pt1 = vk.FindPinnedTable(k1_tbl);
    if (!pt0 || !pt1) {
        return nullptr;
    }
    if (pt0->columns.find(Lower(k0_col)) == pt0->columns.end() ||
        pt0->columns.find(Lower(v0_col)) == pt0->columns.end() ||
        pt1->columns.find(Lower(k1_col)) == pt1->columns.end() ||
        pt1->columns.find(Lower(v1_col)) == pt1->columns.end()) {
        return nullptr;
    }

    // 큰 테이블을 fact(probe), 작은 테이블을 dim(build)으로 자동 정렬
    const PinnedTable *fact_pt = pt0;
    const PinnedTable *dim_pt = pt1;
    std::string fk = k0_col, fv = v0_col, dk = k1_col, dv = v1_col;
    if (pt1->row_count > pt0->row_count) {
        fact_pt = pt1;
        dim_pt = pt0;
        fk = k1_col; fv = v1_col;
        dk = k0_col; dv = v0_col;
    }

    if (fact_pt->row_count < 100000u) {
        return nullptr;
    }

    vector<Value> args = {
        Value(fact_pt->name),
        Value(dim_pt->name),
        Value(fk),
        Value(fv),
        Value(dk),
        Value(dv)
    };
    vector<LogicalType> exp_types;
    for (const auto &e : aggr.expressions) exp_types.push_back(e->GetReturnType());
    return MakeTableFnGet(input, "duckgpu_hash_join", args, aggr.aggregate_index, exp_types);
}

static unique_ptr<LogicalOperator> OptimizeNode(OptimizerExtensionInput &input,
                                                unique_ptr<LogicalOperator> op,
                                                bool auto_stream,
                                                std::vector<BindingRemap> &remaps) {
    if (!op) {
        return op;
    }

    if (op->type == LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY) {
        auto &aggr = op->Cast<LogicalAggregate>();
        if (auto rewritten = TryRewriteFilterSum(input, aggr, auto_stream)) {
            return rewritten;
        }
        BindingRemap remap;
        if (auto rewritten = TryRewriteHashJoin(input, aggr)) {
            return rewritten;
        }
        if (auto rewritten = TryRewriteGroupBy(input, aggr, remap)) {
            if (remap.active) {
                remaps.push_back(remap);
            }
            return rewritten;
        }
    }

    for (auto &child : op->children) {
        child = OptimizeNode(input, std::move(child), auto_stream, remaps);
    }

    for (const auto &r : remaps) {
        RemapBindingsInOperator(*op, r);
    }
    return op;
}

static void DuckGpuPreOptimize(OptimizerExtensionInput &input, unique_ptr<LogicalOperator> &plan) {
    auto &context = input.context;
    Value enabled_val;
    if (context.TryGetCurrentSetting("duckgpu_enabled", enabled_val)) {
        if (!enabled_val.IsNull() && !enabled_val.GetValue<bool>()) {
            return;
        }
    }
    bool auto_stream = false;
    Value stream_val;
    if (context.TryGetCurrentSetting("duckgpu_auto_stream", stream_val) && !stream_val.IsNull()) {
        auto_stream = stream_val.GetValue<bool>();
    }
    std::vector<BindingRemap> remaps;
    plan = OptimizeNode(input, std::move(plan), auto_stream, remaps);
}

} // namespace

void RegisterDuckGpuOptimizerAndOptions(ExtensionLoader &loader) {
    auto &db = loader.GetDatabaseInstance();
    auto &config = DBConfig::GetConfig(db);

    config.AddExtensionOption(
        "duckgpu_enabled",
        "Automatically offload eligible SQL queries on pinned tables to DuckGPU Vulkan kernels",
        LogicalType::BOOLEAN,
        Value::BOOLEAN(true)
    );
    config.AddExtensionOption(
        "duckgpu_auto_stream",
        "Automatically stream unpinned large DOUBLE tables via 4MBx2 ping-pong buffers",
        LogicalType::BOOLEAN,
        Value::BOOLEAN(false)
    );
    config.AddExtensionOption(
        "duckgpu_stream_min_rows",
        "Minimum estimated row count to trigger automatic unpinned GPU streaming",
        LogicalType::UBIGINT,
        Value::UBIGINT(1000000));

    OptimizerExtension ext;
    ext.pre_optimize_function = DuckGpuPreOptimize;
    OptimizerExtension::Register(config, std::move(ext));
}

} // namespace duckgpu
