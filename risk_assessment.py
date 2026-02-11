"""
风险评估与蒙特卡洛模拟模块

功能：
1. 蒙特卡洛模拟 — 模拟投资组合在不同市场情景下的收益分布
2. 风险指标计算 — VaR (在险价值)、CVaR (条件在险价值)、最大回撤
3. 情景分析 — 正常/衰退/繁荣三种宏观经济情景
4. 压力测试 — 极端市场条件下的投资组合表现
"""

import random
import math
from dataclasses import dataclass


# ──────────────────────────── 数据结构 ────────────────────────────

@dataclass
class Asset:
    """资产定义"""
    name: str
    weight: float          # 投资组合中的权重
    expected_return: float  # 年化预期收益率
    volatility: float       # 年化波动率


@dataclass
class SimulationResult:
    """单次模拟结果"""
    returns: list           # 每期收益率序列
    cumulative_return: float  # 累计收益率
    max_drawdown: float       # 最大回撤


# ──────────────────────────── 工具函数 ────────────────────────────

def normal_random(mu=0.0, sigma=1.0):
    """Box-Muller 变换生成正态分布随机数（不依赖 numpy）"""
    u1 = random.random()
    u2 = random.random()
    z = math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)
    return mu + sigma * z


def percentile(data, pct):
    """计算百分位数"""
    sorted_data = sorted(data)
    k = (len(sorted_data) - 1) * (pct / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return sorted_data[int(k)]
    return sorted_data[f] * (c - k) + sorted_data[c] * (k - f)


# ──────────────────────────── 核心模拟 ────────────────────────────

def simulate_portfolio(assets, num_periods=252, dt=1 / 252):
    """
    模拟投资组合在 num_periods 个交易日内的表现。
    使用几何布朗运动 (GBM) 模型。
    """
    period_returns = []
    cumulative = 1.0
    peak = 1.0
    max_drawdown = 0.0

    for _ in range(num_periods):
        portfolio_return = 0.0
        for asset in assets:
            drift = (asset.expected_return - 0.5 * asset.volatility ** 2) * dt
            shock = asset.volatility * math.sqrt(dt) * normal_random()
            asset_return = math.exp(drift + shock) - 1
            portfolio_return += asset.weight * asset_return

        period_returns.append(portfolio_return)
        cumulative *= (1 + portfolio_return)
        peak = max(peak, cumulative)
        drawdown = (peak - cumulative) / peak
        max_drawdown = max(max_drawdown, drawdown)

    return SimulationResult(
        returns=period_returns,
        cumulative_return=cumulative - 1,
        max_drawdown=max_drawdown,
    )


def monte_carlo_simulation(assets, num_simulations=10000, num_periods=252):
    """运行蒙特卡洛模拟"""
    results = []
    for _ in range(num_simulations):
        result = simulate_portfolio(assets, num_periods)
        results.append(result)
    return results


# ──────────────────────────── 风险指标 ────────────────────────────

def calculate_var(returns, confidence=95):
    """计算 VaR (在险价值)"""
    return -percentile(returns, 100 - confidence)


def calculate_cvar(returns, confidence=95):
    """计算 CVaR (条件在险价值 / 期望尾部损失)"""
    var = -calculate_var(returns, confidence)
    tail_losses = [r for r in returns if r <= var]
    if not tail_losses:
        return -var
    return -sum(tail_losses) / len(tail_losses)


def calculate_sharpe_ratio(returns, risk_free_rate=0.03):
    """计算夏普比率"""
    n = len(returns)
    mean_return = sum(returns) / n
    std_dev = math.sqrt(sum((r - mean_return) ** 2 for r in returns) / (n - 1))
    if std_dev == 0:
        return 0
    return (mean_return - risk_free_rate) / std_dev


# ──────────────────────────── 情景分析 ────────────────────────────

SCENARIOS = {
    "正常市场": {"return_adj": 1.0, "vol_adj": 1.0},
    "经济衰退": {"return_adj": -0.5, "vol_adj": 1.8},
    "经济繁荣": {"return_adj": 1.5, "vol_adj": 0.7},
    "高波动市场": {"return_adj": 0.8, "vol_adj": 2.5},
    "黑天鹅事件": {"return_adj": -2.0, "vol_adj": 3.5},
}


def scenario_analysis(assets, scenario_name, num_simulations=5000):
    """在指定宏观情景下运行模拟"""
    scenario = SCENARIOS[scenario_name]
    adjusted_assets = []
    for a in assets:
        adjusted_assets.append(Asset(
            name=a.name,
            weight=a.weight,
            expected_return=a.expected_return * scenario["return_adj"],
            volatility=a.volatility * scenario["vol_adj"],
        ))
    return monte_carlo_simulation(adjusted_assets, num_simulations)


# ──────────────────────────── 压力测试 ────────────────────────────

def stress_test(assets, shock_magnitude=-0.30, num_simulations=5000):
    """
    压力测试：在投资组合遭受一次性冲击后，模拟后续恢复情况。
    shock_magnitude: 一次性冲击幅度（如 -0.30 表示暴跌 30%）
    """
    results = monte_carlo_simulation(assets, num_simulations, num_periods=126)
    stressed_returns = []
    for r in results:
        adjusted = (1 + shock_magnitude) * (1 + r.cumulative_return) - 1
        stressed_returns.append(adjusted)
    return stressed_returns


# ──────────────────────────── 文本直方图 ────────────────────────────

def text_histogram(data, bins=20, width=50):
    """在终端中绘制文本直方图"""
    min_val = min(data)
    max_val = max(data)
    bin_width = (max_val - min_val) / bins
    if bin_width == 0:
        print("  所有数据相同，无法绘制直方图")
        return

    counts = [0] * bins
    for v in data:
        idx = int((v - min_val) / bin_width)
        idx = min(idx, bins - 1)
        counts[idx] += 1

    max_count = max(counts)
    for i in range(bins):
        lo = min_val + i * bin_width
        hi = lo + bin_width
        bar_len = int(counts[i] / max_count * width) if max_count > 0 else 0
        bar = "\u2588" * bar_len
        print(f"  {lo:>7.2%} ~ {hi:>7.2%} | {bar} ({counts[i]})")


# ──────────────────────────── 主程序 ────────────────────────────

def main():
    random.seed(42)  # 固定种子以便复现

    # ---- 定义投资组合 ----
    portfolio = [
        Asset("股票 (沪深300)", weight=0.40, expected_return=0.10, volatility=0.25),
        Asset("债券 (国债)",     weight=0.30, expected_return=0.04, volatility=0.05),
        Asset("黄金",           weight=0.15, expected_return=0.06, volatility=0.18),
        Asset("现金等价物",      weight=0.15, expected_return=0.02, volatility=0.01),
    ]

    initial_capital = 1_000_000  # 100 万元

    print("=" * 70)
    print("              风 险 评 估 与 蒙 特 卡 洛 模 拟")
    print("=" * 70)

    # ---- 投资组合概况 ----
    print("\n【投资组合构成】")
    print(f"  {'资产':<16} {'权重':>6} {'预期收益':>8} {'波动率':>8}")
    print("  " + "-" * 42)
    for a in portfolio:
        print(f"  {a.name:<16} {a.weight:>6.0%} {a.expected_return:>8.1%} {a.volatility:>8.1%}")
    print(f"\n  初始资金: ¥{initial_capital:,.0f}")

    weighted_return = sum(a.weight * a.expected_return for a in portfolio)
    weighted_vol = math.sqrt(sum((a.weight * a.volatility) ** 2 for a in portfolio))
    print(f"  组合预期年化收益: {weighted_return:.2%}")
    print(f"  组合近似年化波动: {weighted_vol:.2%}")

    # ---- 蒙特卡洛模拟 ----
    print("\n" + "=" * 70)
    print("【蒙特卡洛模拟】 10,000 次模拟 · 252 个交易日")
    print("=" * 70)

    results = monte_carlo_simulation(portfolio, num_simulations=10000, num_periods=252)
    cumulative_returns = [r.cumulative_return for r in results]
    max_drawdowns = [r.max_drawdown for r in results]

    mean_return = sum(cumulative_returns) / len(cumulative_returns)
    median_return = percentile(cumulative_returns, 50)
    std_return = math.sqrt(
        sum((r - mean_return) ** 2 for r in cumulative_returns) / (len(cumulative_returns) - 1)
    )

    print(f"\n  年度累计收益率分布:")
    print(f"    平均值:    {mean_return:>8.2%}")
    print(f"    中位数:    {median_return:>8.2%}")
    print(f"    标准差:    {std_return:>8.2%}")
    print(f"    最优情况:  {max(cumulative_returns):>8.2%}")
    print(f"    最差情况:  {min(cumulative_returns):>8.2%}")

    # VaR & CVaR
    var_95 = calculate_var(cumulative_returns, 95)
    var_99 = calculate_var(cumulative_returns, 99)
    cvar_95 = calculate_cvar(cumulative_returns, 95)
    cvar_99 = calculate_cvar(cumulative_returns, 99)

    print(f"\n  【风险指标】")
    print(f"    VaR  (95%):  {var_95:>8.2%}   ←  95% 的概率年度损失不超过此值")
    print(f"    VaR  (99%):  {var_99:>8.2%}   ←  99% 的概率年度损失不超过此值")
    print(f"    CVaR (95%):  {cvar_95:>8.2%}   ←  超过 VaR 时的平均损失")
    print(f"    CVaR (99%):  {cvar_99:>8.2%}   ←  超过 VaR 时的平均损失")

    mean_max_dd = sum(max_drawdowns) / len(max_drawdowns)
    worst_dd = max(max_drawdowns)
    print(f"    平均最大回撤: {mean_max_dd:>8.2%}")
    print(f"    最恶劣回撤:   {worst_dd:>8.2%}")

    # 资金模拟
    print(f"\n  【资金预测】(初始 ¥{initial_capital:,.0f})")
    for p in [5, 25, 50, 75, 95]:
        ret = percentile(cumulative_returns, p)
        final_val = initial_capital * (1 + ret)
        print(f"    第 {p:>2} 百分位:  ¥{final_val:>12,.0f}  (收益 {ret:>7.2%})")

    # 收益率分布直方图
    print(f"\n  【收益率分布直方图】")
    text_histogram(cumulative_returns, bins=25, width=45)

    # ---- 情景分析 ----
    print("\n" + "=" * 70)
    print("【情景分析】 五种宏观经济情景 · 各 5,000 次模拟")
    print("=" * 70)

    for name in SCENARIOS:
        sc_results = scenario_analysis(portfolio, name, num_simulations=5000)
        sc_returns = [r.cumulative_return for r in sc_results]
        sc_mean = sum(sc_returns) / len(sc_returns)
        sc_var = calculate_var(sc_returns, 95)
        sc_worst = min(sc_returns)
        sc_best = max(sc_returns)
        loss_prob = sum(1 for r in sc_returns if r < 0) / len(sc_returns)

        print(f"\n  [{name}]")
        print(f"    平均收益: {sc_mean:>8.2%}  |  VaR(95%): {sc_var:>8.2%}  |  亏损概率: {loss_prob:>6.1%}")
        print(f"    最差: {sc_worst:>8.2%}  |  最优: {sc_best:>8.2%}")

    # ---- 压力测试 ----
    print("\n" + "=" * 70)
    print("【压力测试】 市场暴跌后的半年恢复模拟")
    print("=" * 70)

    for shock in [-0.10, -0.20, -0.30, -0.50]:
        stressed = stress_test(portfolio, shock_magnitude=shock, num_simulations=5000)
        s_mean = sum(stressed) / len(stressed)
        s_recovery = sum(1 for r in stressed if r >= 0) / len(stressed)
        s_worst = min(stressed)

        print(f"\n  冲击: {shock:>6.0%}")
        print(f"    半年后平均总收益: {s_mean:>8.2%}  |  恢复到初始值概率: {s_recovery:>6.1%}  |  最差: {s_worst:>8.2%}")

    # ---- 风险评级 ----
    print("\n" + "=" * 70)
    print("【综合风险评级】")
    print("=" * 70)

    risk_score = 0
    if var_95 > 0.15:
        risk_score += 3
    elif var_95 > 0.10:
        risk_score += 2
    else:
        risk_score += 1

    if mean_max_dd > 0.20:
        risk_score += 3
    elif mean_max_dd > 0.10:
        risk_score += 2
    else:
        risk_score += 1

    loss_probability = sum(1 for r in cumulative_returns if r < 0) / len(cumulative_returns)
    if loss_probability > 0.40:
        risk_score += 3
    elif loss_probability > 0.25:
        risk_score += 2
    else:
        risk_score += 1

    risk_levels = {
        range(3, 5): ("低风险", "该投资组合整体风险可控，适合稳健型投资者。"),
        range(5, 7): ("中等风险", "该投资组合存在一定波动，适合平衡型投资者。"),
        range(7, 10): ("高风险", "该投资组合波动较大，需要较强的风险承受能力。"),
    }

    for score_range, (level, desc) in risk_levels.items():
        if risk_score in score_range:
            print(f"\n  风险评分: {risk_score}/9")
            print(f"  风险等级: {level}")
            print(f"  评估建议: {desc}")
            break

    print(f"\n  关键数据:")
    print(f"    · 年度亏损概率:       {loss_probability:>6.1%}")
    print(f"    · VaR(95%):           {var_95:>6.2%}")
    print(f"    · 平均最大回撤:       {mean_max_dd:>6.2%}")
    print(f"    · 夏普比率:           {calculate_sharpe_ratio(cumulative_returns):>6.2f}")

    print("\n" + "=" * 70)
    print("  模拟完成。以上结果基于历史参数假设，不构成投资建议。")
    print("=" * 70)


if __name__ == "__main__":
    main()
