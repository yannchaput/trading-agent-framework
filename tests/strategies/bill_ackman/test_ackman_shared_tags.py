from trading_agent_framework.fundamentals import sec
from trading_agent_strategies.bill_ackman.screen.annual_figures import ANNUAL_FLOW_TAGS


def test_the_cash_flow_tags_are_shared_with_bill_ackmans_screen() -> None:
    assert ANNUAL_FLOW_TAGS["operating_cash_flow"] is sec.CASH_FLOW_TAGS["operating_cash_flow"]
    assert ANNUAL_FLOW_TAGS["capex"] is sec.CASH_FLOW_TAGS["capex"]
