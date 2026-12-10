# 在项目根目录执行：. ./scripts/env-local.example.ps1
# 当前终端生效。使用云端SSH转发时，Ollama、Neo4j地址仍为本机回环地址。
$env:NEO4J_URL = 'http://127.0.0.1:7474'
$env:NEO4J_USER = 'neo4j'
$env:NEO4J_DBNAME = 'neo4j'
if (-not $env:NEO4J_PASSWORD) {
    $ragNeo4jSecret = Read-Host '输入已设置的 Neo4j 密码' -AsSecureString
    $env:NEO4J_PASSWORD = [System.Net.NetworkCredential]::new('', $ragNeo4jSecret).Password
}
$env:OLLAMA_HOST = 'http://127.0.0.1:11434'
$env:OLLAMA_QWEN_MODEL = 'qwen2.5:3b'
$env:OLLAMA_NUM_CTX = '8192'
$env:NER_DEVICE = 'cpu'
$env:DOC_MIN_SCORE = '0.18'
$env:DOC_ANSWER_SCORE = '0.18'
$env:DOC_TOP_K = '5'
$env:DOC_MAX_PER_SOURCE = '2'
$env:HF_HOME = Join-Path (Get-Location).Path '.cache/huggingface'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
