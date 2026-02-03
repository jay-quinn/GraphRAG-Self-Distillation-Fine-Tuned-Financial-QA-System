#!/usr/bin/env python3
"""验证所有评估指标值在 [0, 1] 范围内（任务 12.3）。"""
import json
from pathlib import Path

def validate_metrics(json_file: Path) -> tuple[bool, list[str]]:
    """验证指标值范围。

    Returns:
        (是否通过, 错误信息列表)
    """
    errors = []

    try:
        with open(json_file) as f:
            data = json.load(f)

        metrics = data.get("metrics", {})
        if not metrics:
            errors.append(f"文件 {json_file.name} 缺少 metrics 字段")
            return False, errors

        for metric_name, value in metrics.items():
            if not isinstance(value, (int, float)):
                errors.append(f"{json_file.name}: {metric_name} = {value} (非数值)")
                continue

            if value < 0 or value > 1:
                errors.append(f"{json_file.name}: {metric_name} = {value:.4f} (超出 [0, 1])")

            if not (value == value):  # NaN 检查
                errors.append(f"{json_file.name}: {metric_name} = NaN")

            if value == float('inf') or value == float('-inf'):
                errors.append(f"{json_file.name}: {metric_name} = Inf")

    except Exception as e:
        errors.append(f"{json_file.name}: 读取失败 - {e}")
        return False, errors

    return len(errors) == 0, errors


def main():
    """主函数：验证所有 JSON 文件的指标值。"""
    results_dir = Path("results")
    modes = ["dense", "sparse", "colbert", "hybrid"]

    print("="*60)
    print("任务 12.3：验证所有指标值在 [0, 1] 范围内")
    print("="*60)

    all_passed = True
    total_files = 0
    passed_files = 0

    for mode in modes:
        mode_dir = results_dir / mode
        if not mode_dir.exists():
            print(f"\n⚠️  模式目录不存在: {mode_dir}")
            continue

        print(f"\n检查 {mode} 模式...")
        json_files = list(mode_dir.glob("*.json"))

        if not json_files:
            print(f"  ⚠️  未找到 JSON 文件")
            continue

        for json_file in sorted(json_files):
            total_files += 1
            passed, errors = validate_metrics(json_file)

            if passed:
                print(f"  ✅ {json_file.name}")
                passed_files += 1
            else:
                print(f"  ❌ {json_file.name}")
                for error in errors:
                    print(f"      {error}")
                all_passed = False

    print("\n" + "="*60)
    print("验证结果汇总")
    print("="*60)
    print(f"总文件数: {total_files}")
    print(f"通过: {passed_files}")
    print(f"失败: {total_files - passed_files}")

    if all_passed:
        print("\n✅ 所有指标值均在 [0, 1] 范围内，验证通过！")
        return 0
    else:
        print("\n❌ 存在超出范围或无效的指标值，验证失败！")
        return 1


if __name__ == "__main__":
    import sys
    sys.exit(main())
