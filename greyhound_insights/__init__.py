"""
greyhound-insights — a natural-language analytics SDK for greyhound racing data.

Ask questions about greyhound racing in plain English and get grounded,
data-backed answers. greyhound-insights turns a question into GreyhoundAPI
calls with an LLM (OpenAI or Anthropic/Claude), fetches the real racing data,
and answers with the numbers it used — a retrieval-grounded agent over greyhound
racing statistics and results, not a guess.

    from greyhound_insights import GreyhoundInsights, OpenAIProvider

    gi = GreyhoundInsights(OpenAIProvider(model="gpt-4o-mini"), api_key="gapi_...")
    print(gi.ask("Which trainer had the most winners at Romford last month?").answer)

Everything is experimental analysis for research and education — not betting
advice. Get a GreyhoundAPI key (free sandbox available) at https://greyhoundapi.com.
"""
from .core import GreyhoundInsights, Insight, InsightsError, DISCLAIMER
from .providers import (
    Provider,
    OpenAIProvider,
    AnthropicProvider,
    CallableProvider,
    ProviderError,
    Turn,
    ToolCall,
)
from .tools import Tool, ToolRegistry, default_registry, default_tools

__version__ = "0.1.0"

__all__ = [
    "GreyhoundInsights",
    "Insight",
    "InsightsError",
    "DISCLAIMER",
    "Provider",
    "OpenAIProvider",
    "AnthropicProvider",
    "CallableProvider",
    "ProviderError",
    "Turn",
    "ToolCall",
    "Tool",
    "ToolRegistry",
    "default_registry",
    "default_tools",
    "__version__",
]
