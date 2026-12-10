# 在项目根目录执行：source scripts/env-autodl.example.sh
# 当前终端生效；不会修改 ~/.bashrc 或系统配置。
export NEO4J_URL='http://127.0.0.1:7474'
export NEO4J_USER='neo4j'
export NEO4J_DBNAME='neo4j'
if [ -z "${NEO4J_PASSWORD:-}" ]; then
    read -rsp '输入已设置的 Neo4j 密码: ' NEO4J_PASSWORD
    echo
fi
export NEO4J_PASSWORD
export OLLAMA_HOST='http://127.0.0.1:11434'
export OLLAMA_QWEN_MODEL='qwen2.5:14b'
export OLLAMA_NUM_CTX='8192'
export NER_DEVICE='cuda:0'
export DOC_MIN_SCORE='0.18'
export DOC_ANSWER_SCORE='0.18'
export DOC_TOP_K='5'
export DOC_MAX_PER_SOURCE='2'
export HF_HOME="$PWD/.cache/huggingface"
export HF_HUB_OFFLINE='1'
export TRANSFORMERS_OFFLINE='1'
