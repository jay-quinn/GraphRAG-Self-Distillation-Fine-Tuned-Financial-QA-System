#!/bin/bash
# 完整流程自动化脚本
# 一键运行从数据预处理到评估的完整流程

set -e

# 颜色输出
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

echo_info() {
    echo -e "${GREEN}[INFO]${NC} $1"
}

echo_warn() {
    echo -e "${YELLOW}[WARN]${NC} $1"
}

echo_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

print_header() {
    echo ""
    echo "========================================"
    echo "$1"
    echo "========================================"
}

# 检查环境
check_environment() {
    print_header "检查环境配置"

    # 检查 .env 文件
    if [ ! -f .env ]; then
        echo_error ".env 文件不存在"
        echo "请复制 .env.example 并配置:"
        echo "  cp .env.example .env"
        exit 1
    fi

    source .env

    # 检查必需的环境变量
    local required_vars=(
        "AZURE_DOCUMENT_INTELLIGENCE_ENDPOINT"
        "AZURE_DOCUMENT_INTELLIGENCE_KEY"
        "GEMINI_API_KEY"
        "NEO4J_URI"
        "NEO4J_USERNAME"
        "NEO4J_PASSWORD"
    )

    for var in "${required_vars[@]}"; do
        if [ -z "${!var}" ]; then
            echo_error "缺少必需的环境变量: $var"
            exit 1
        fi
    done

    echo_info "✓ 环境配置检查通过"
}

# 步骤选择
select_steps() {
    echo ""
    echo "请选择要运行的步骤:"
    echo "  1. 数据预处理 (PDF → Markdown)"
    echo "  2. 负样本生成"
    echo "  3. 数据集划分"
    echo "  4. 模型微调"
    echo "  5. GraphRAG 构建"
    echo "  6. Neo4j 导入"
    echo "  7. 评估"
    echo "  8. 集成测试"
    echo "  a. 运行全部"
    echo ""
    read -p "请输入选项 (多个选项用空格分隔): " choices

    if [[ "$choices" == "a" ]]; then
        RUN_ALL=true
    else
        RUN_ALL=false
        for choice in $choices; do
            case $choice in
                1) RUN_PREPROCESSING=true ;;
                2) RUN_NEGATIVE_SAMPLING=true ;;
                3) RUN_SPLIT=true ;;
                4) RUN_FINETUNING=true ;;
                5) RUN_GRAPHRAG=true ;;
                6) RUN_NEO4J=true ;;
                7) RUN_EVALUATION=true ;;
                8) RUN_INTEGRATION_TEST=true ;;
                *) echo_warn "未知选项: $choice" ;;
            esac
        done
    fi
}

# 步骤 1: 数据预处理
run_preprocessing() {
    if [[ "$RUN_ALL" == true ]] || [[ "$RUN_PREPROCESSING" == true ]]; then
        print_header "步骤 1: 数据预处理"
        bash scripts/run_preprocessing.sh
    fi
}

# 步骤 2: 负样本生成
run_negative_sampling() {
    if [[ "$RUN_ALL" == true ]] || [[ "$RUN_NEGATIVE_SAMPLING" == true ]]; then
        print_header "步骤 2: 负样本生成"
        bash scripts/run_negative_sampling.sh
    fi
}

# 步骤 3: 数据集划分
run_split() {
    if [[ "$RUN_ALL" == true ]] || [[ "$RUN_SPLIT" == true ]]; then
        print_header "步骤 3: 数据集划分"

        if [ ! -f "data/training/hard_negatives.json" ]; then
            echo_error "负样本数据不存在,请先运行步骤 2"
            exit 1
        fi

        python src/evaluation/split_dataset.py \
            --input data/training/hard_negatives.json \
            --output-dir data/splits \
            --train-ratio 0.7 \
            --val-ratio 0.15 \
            --test-ratio 0.15

        echo_info "✓ 数据集划分完成"
    fi
}

# 步骤 4: 模型微调
run_finetuning() {
    if [[ "$RUN_ALL" == true ]] || [[ "$RUN_FINETUNING" == true ]]; then
        print_header "步骤 4: 模型微调"

        if [ ! -f "data/splits/train.jsonl" ]; then
            echo_error "训练数据不存在,请先运行步骤 3"
            exit 1
        fi

        bash scripts/run_finetuning.sh
    fi
}

# 步骤 5: GraphRAG 构建
run_graphrag() {
    if [[ "$RUN_ALL" == true ]] || [[ "$RUN_GRAPHRAG" == true ]]; then
        print_header "步骤 5: GraphRAG 构建"
        bash scripts/run_graphrag.sh
    fi
}

# 步骤 6: Neo4j 导入
run_neo4j() {
    if [[ "$RUN_ALL" == true ]] || [[ "$RUN_NEO4J" == true ]]; then
        print_header "步骤 6: Neo4j 导入"
        bash scripts/run_neo4j_import.sh
    fi
}

# 步骤 7: 评估
run_evaluation() {
    if [[ "$RUN_ALL" == true ]] || [[ "$RUN_EVALUATION" == true ]]; then
        print_header "步骤 7: 评估"
        bash scripts/run_evaluation.sh
    fi
}

# 步骤 8: 集成测试
run_integration_test() {
    if [[ "$RUN_ALL" == true ]] || [[ "$RUN_INTEGRATION_TEST" == true ]]; then
        print_header "步骤 8: 集成测试"
        python src/evaluation/integration_test.py --quick
    fi
}

# 主函数
main() {
    echo "========================================"
    echo "BGE-M3 + GraphRAG 金融问答系统"
    echo "完整流程自动化脚本"
    echo "========================================"

    # 检查环境
    check_environment

    # 选择步骤
    if [ $# -eq 0 ]; then
        select_steps
    else
        case $1 in
            all)
                RUN_ALL=true
                ;;
            test)
                RUN_INTEGRATION_TEST=true
                ;;
            *)
                echo_error "未知参数: $1"
                echo "用法: $0 [all|test]"
                exit 1
                ;;
        esac
    fi

    # 记录开始时间
    start_time=$(date +%s)

    # 运行各步骤
    run_preprocessing
    run_negative_sampling
    run_split
    run_finetuning
    run_graphrag
    run_neo4j
    run_evaluation
    run_integration_test

    # 计算耗时
    end_time=$(date +%s)
    elapsed=$((end_time - start_time))
    hours=$((elapsed / 3600))
    minutes=$(((elapsed % 3600) / 60))
    seconds=$((elapsed % 60))

    # 完成提示
    print_header "完成"
    echo_info "总耗时: ${hours}h ${minutes}m ${seconds}s"
    echo ""
    echo "结果目录:"
    echo "  - Markdown 文档: data/markdown/"
    echo "  - 训练数据: data/training/"
    echo "  - 数据集: data/splits/"
    echo "  - 微调模型: ${FINETUNED_EMBEDDING_PATH}"
    echo "  - GraphRAG 输出: data/graphrag/output/"
    echo "  - 评估结果: results/"
    echo ""
    echo "访问 Neo4j Browser: http://localhost:7474"
}

# 运行主函数
main "$@"
