"""
Tavily API 连通性测试脚本。

用于验证 Tavily Search API 的安装状态和密钥有效性。
运行方式：
    python test_tavily_api.py

若返回搜索结果，说明 Tavily 已正确配置；否则请检查：
  1. 是否已安装 tavily-python：pip install tavily-python
  2. API 密钥是否有效（可在 https://tavily.com 获取）
"""

from tavily import TavilyClient

# 换成你 debate_config.py 里的 TAVILY_API_KEY
client = TavilyClient(api_key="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")

try:
    print("[Step 1/2] Testing Tavily API...")
    response = client.search("2021 峰爆 票房", include_raw_content=False)
    print("[Step 2/2] Result:")
    print("[OK] 搜索成功！获取到结果：")
    print(response)
except Exception as e:
    print(f"[FAIL] 搜索失败！错误信息：{e}")