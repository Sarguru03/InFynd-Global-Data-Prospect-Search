"""Compatibility import for callers using the former subsector tool name."""

from src.tools.industry import global_classify_industry_tool

global_classify_subsector_tool = global_classify_industry_tool
