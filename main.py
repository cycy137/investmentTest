"""
Investment Advisor Tool
使用 Gemini API + LangGraph 构建的智能投资顾问
"""

import os
from typing import Annotated, List, Optional
from typing_extensions import TypedDict
from dotenv import load_dotenv

# ── LangGraph ──────────────────────────────────────────────
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages      # ✅ FIX 1: 必须用这个 reducer
from langgraph.prebuilt import ToolNode

# ── LangChain ──────────────────────────────────────────────
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_core.tools import tool

# ── Web scraping ───────────────────────────────────────────
import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin, urlparse

load_dotenv()


# ─────────────────────────────────────────────────────────────
# 1. State
# ─────────────────────────────────────────────────────────────
class InvestmentState(TypedDict):
    # ✅ FIX 1: add_messages 让消息自动追加，而不是整体替换
    messages:        Annotated[List, add_messages]
    capital:         Optional[float]
    target_return:   Optional[float]
    period_months:   Optional[int]
    risk_level:      Optional[str]
    specific_stock:  Optional[str]
    search_results:  List[dict]
    investment_plan: Optional[str]
    search_depth:    int


# ─────────────────────────────────────────────────────────────
# 2. Deep Web Search helpers
# ─────────────────────────────────────────────────────────────
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}

def fetch_page(url: str, timeout: int = 8) -> str:
    try:
        resp = requests.get(url, headers=HEADERS, timeout=timeout)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")
        for tag in soup(["script", "style", "nav", "footer"]):
            tag.decompose()
        return soup.get_text(separator=" ", strip=True)[:3000]
    except Exception as e:
        return f"[Error fetching {url}: {e}]"

def extract_links(url: str) -> List[str]:
    try:
        resp = requests.get(url, headers=HEADERS, timeout=8)
        soup = BeautifulSoup(resp.text, "html.parser")
        base = f"{urlparse(url).scheme}://{urlparse(url).netloc}"
        links = []
        for a in soup.find_all("a", href=True):
            full = urljoin(base, a["href"])
            if full.startswith("http") and full not in links:
                links.append(full)
        return links[:10]
    except:
        return []

def score_relevance(text: str, query: str) -> float:
    kws = query.lower().split()
    tl  = text.lower()
    return sum(tl.count(k) for k in kws)

def is_finance_url(url: str) -> bool:
    patterns = ["finance","stock","invest","market","trading",
                "nasdaq","nyse","yahoo","bloomberg","reuters",
                "seekingalpha","motleyfool","cnbc","wsj"]
    return any(p in url.lower() for p in patterns)

def deep_search(query: str, seed_urls: List[str], max_depth: int = 2) -> List[dict]:
    results, visited = [], set()
    def crawl(url: str, depth: int):
        if depth > max_depth or url in visited or len(results) >= 15:
            return
        visited.add(url)
        print(f"  [深度{depth}] 抓取: {url}")
        content = fetch_page(url)
        results.append({"url": url, "depth": depth, "content": content,
                        "relevant_score": score_relevance(content, query)})
        if depth < max_depth:
            for link in extract_links(url):
                if is_finance_url(link):
                    crawl(link, depth + 1)
    for url in seed_urls:
        crawl(url, 1)
    return sorted(results, key=lambda x: x["relevant_score"], reverse=True)

def get_seed_urls(symbol: str) -> List[str]:
    s = symbol.upper()
    return [
        f"https://finance.yahoo.com/quote/{s}",
        f"https://finance.yahoo.com/quote/{s}/analysis",
        f"https://stockanalysis.com/stocks/{s.lower()}/",
        f"https://www.marketwatch.com/investing/stock/{s.lower()}",
        f"https://seekingalpha.com/symbol/{s}",
    ]


# ─────────────────────────────────────────────────────────────
# 3. Tools
# ─────────────────────────────────────────────────────────────
@tool
def search_stock_deep(stock_symbol: str) -> str:
    """
    Deep multi-layer web search for a specific stock.
    Crawls financial websites and their linked pages to gather comprehensive data.
    Args:
        stock_symbol: Stock ticker symbol e.g. AAPL, TSLA, NVDA
    """
    print(f"\n🔍 开始深度搜索: {stock_symbol}")
    results = deep_search(
        query=f"{stock_symbol} stock analysis buy sell recommendation",
        seed_urls=get_seed_urls(stock_symbol),
        max_depth=2
    )
    if not results:
        return f"未能获取 {stock_symbol} 的搜索结果，请检查股票代码。"
    summary = f"=== {stock_symbol} 深度搜索结果 (共抓取 {len(results)} 个页面) ===\n\n"
    for i, r in enumerate(results[:6], 1):
        summary += f"【来源 {i}】(深度:{r['depth']}) {r['url']}\n{r['content'][:800]}\n\n{'─'*50}\n\n"
    return summary


@tool
def calculate_investment_allocation(
        capital: float,
        target_return_pct: float,
        period_months: int,
        risk_level: str
) -> str:
    """
    Calculate optimal investment allocation based on user's financial goals.
    Args:
        capital: Total investment capital in USD
        target_return_pct: Target return percentage e.g. 20 for 20%
        period_months: Investment period in months
        risk_level: 'low', 'medium', or 'high'
    """
    target_amount          = capital * (1 + target_return_pct / 100)
    monthly_return_needed  = (target_return_pct / 100) / period_months * 100

    allocations = {
        "low":    {"bonds_etf": 40, "index_fund": 35, "blue_chip_stocks": 20, "cash": 5,
                   "description": "保守型：以债券ETF和指数基金为主，追求稳健收益"},
        "medium": {"index_fund": 30, "growth_stocks": 35, "sector_etf": 25, "cash": 10,
                   "description": "平衡型：成长股+指数基金组合，兼顾收益与风险"},
        "high":   {"growth_stocks": 50, "speculative_stocks": 25, "crypto_etf": 15, "cash": 10,
                   "description": "激进型：以成长股为主，追求高回报但波动大"},
    }
    alloc = allocations.get(risk_level.lower(), allocations["medium"])
    out = (f"\n📊 投资配置分析报告\n{'═'*33}\n"
           f"💰 初始资金:     ${capital:,.2f}\n"
           f"🎯 目标金额:     ${target_amount:,.2f}\n"
           f"📈 目标收益率:   {target_return_pct}%\n"
           f"⏱️  投资周期:     {period_months} 个月\n"
           f"📉 月均所需收益: {monthly_return_needed:.2f}%\n"
           f"风险等级:       {risk_level.upper()}\n\n"
           f"{'═'*33}\n推荐配置策略: {alloc['description']}\n\n资产配置比例:\n")
    for asset, pct in alloc.items():
        if asset != "description":
            out += f"  • {asset:<25} {pct:>3}%  →  ${capital * pct / 100:,.2f}\n"
    out += f"\n{'═'*33}\n⚠️  风险提示: 投资有风险，以上仅为参考建议，不构成实际投资指导。\n"
    return out


@tool
def get_market_overview() -> str:
    """Fetch current market overview including major indices and trending stocks."""
    content = fetch_page("https://finance.yahoo.com/markets/")
    return f"=== 市场概览 ===\n来源: Yahoo Finance\n{content[:1500]}\n"


# ─────────────────────────────────────────────────────────────
# 4. LLM + Agent
# ─────────────────────────────────────────────────────────────
SYSTEM_PROMPT = """你是一位专业的投资顾问AI助手。你的职责是：

1. 理解用户投资目标：了解资金、目标收益、投资周期和风险偏好
2. 制定投资策略：推荐股票/基金/ETF组合
3. 深度股票分析：用工具进行多层网络搜索，综合多个来源给出买入/持有/卖出建议
4. 量化建议：给出具体的购买数量、比例和价格区间

工作流程：
- 先用 calculate_investment_allocation 工具分析资金配置
- 如需分析特定股票，用 search_stock_deep 进行深度搜索
- 综合所有信息给出明确的投资建议

请始终用中文回答，语气专业但易懂。"""

# ✅ FIX 2: 不用 system_instruction，改用 convert_system_message_to_human=True
#           然后在 messages 里放 SystemMessage —— 这是新版 SDK 唯一正确的方式
llm = ChatGoogleGenerativeAI(
    model="gemini-3-flash-preview",
    google_api_key=os.getenv("GEMINI_API_KEY"),
    temperature=0.3,
    convert_system_message_to_human=True,   # ✅ 自动把 SystemMessage 转成 Gemini 能识别的格式
)

tools_list     = [search_stock_deep, calculate_investment_allocation, get_market_overview]
llm_with_tools = llm.bind_tools(tools_list)


def agent_node(state: InvestmentState) -> dict:
    """主Agent节点"""
    messages = list(state["messages"])

    # 没有 SystemMessage 时，在最前面加一条
    if not messages or not isinstance(messages[0], SystemMessage):
        messages = [SystemMessage(content=SYSTEM_PROMPT)] + messages

    response = llm_with_tools.invoke(messages)

    # ✅ FIX 3: 返回 dict（不是整个 state），让 add_messages reducer 正确追加
    return {"messages": [response]}


def should_continue(state: InvestmentState) -> str:
    last = state["messages"][-1]
    if hasattr(last, "tool_calls") and last.tool_calls:
        return "tools"
    return END


# ─────────────────────────────────────────────────────────────
# 5. Build Graph
# ─────────────────────────────────────────────────────────────
tool_node = ToolNode(tools_list)

graph_builder = StateGraph(InvestmentState)
graph_builder.add_node("agent", agent_node)
graph_builder.add_node("tools", tool_node)
graph_builder.set_entry_point("agent")
graph_builder.add_conditional_edges("agent", should_continue)
graph_builder.add_edge("tools", "agent")

investment_graph = graph_builder.compile()


# ─────────────────────────────────────────────────────────────
# 6. Chat Interface
# ─────────────────────────────────────────────────────────────
def chat(user_input: str, history: List = None) -> tuple:
    """
    单轮对话入口
    history: Human+AI 交替的历史消息列表
    返回: (回复文本, 更新后的历史)
    """
    if history is None:
        history = []

    initial_state: InvestmentState = {
        "messages": list(history) + [HumanMessage(content=user_input)],
        "capital": None, "target_return": None, "period_months": None,
        "risk_level": None, "specific_stock": None,
        "search_results": [], "investment_plan": None, "search_depth": 0,
    }

    result = investment_graph.invoke(initial_state)

    # 找最后一条没有 tool_calls 的 AIMessage 作为最终回复
    ai_reply = None
    for msg in reversed(result["messages"]):
        if isinstance(msg, AIMessage) and not getattr(msg, "tool_calls", None):
            ai_reply = msg
            break
    if ai_reply is None:
        ai_reply = result["messages"][-1]

    # 历史只保留 Human + 最终 AI，过滤掉中间 Tool 消息
    updated_history = list(history) + [HumanMessage(content=user_input), ai_reply]
    return ai_reply.content, updated_history


def main():
    print("=" * 60)
    print("  💰 智能投资顾问 (Gemini + LangGraph)")
    print("  支持: 投资规划 | 股票深度分析 | 仓位建议")
    print("=" * 60)
    print("示例:")
    print("  > 我有5万美元，12个月目标收益20%，中等风险，该怎么投资？")
    print("  > 帮我深度分析NVDA，应该买入吗？")
    print("  输入 'quit' 退出\n")

    conversation_history = []

    while True:
        user_input = input("你: ").strip()
        if not user_input:
            continue
        if user_input.lower() in ["quit", "exit", "q"]:
            print("再见！投资顺利！")
            break

        print("\n🤔 分析中...\n")
        try:
            response_text, conversation_history = chat(user_input, conversation_history)
            print(f"顾问: {response_text}\n")
        except Exception as e:
            print(f"❌ 出错了: {e}\n")
        print("-" * 60)


if __name__ == "__main__":
    main()
