from langgraph.graph import StateGraph, START, END

from utils.state_models import WorkflowState
from agents.routing_agent import route_issue_agent
from agents.summary_rootcause_agent import summary_rootcause_agent
from agents.impact_ranking_agent import impact_ranking_agent
from agents.retrieval_agent import retrieval_agent
from agents.recommendation_report_agent import recommendation_report_agent


def build_multi_agent_rag_graph(
    client,
    chat_deployment: str,
    embedding_deployment: str,
    retrieval_index_rows,
    top_k: int = 3,
    temperature: float = 0.2,
):
    def summary_node(state: WorkflowState) -> WorkflowState:
        return summary_rootcause_agent(
            state,
            client=client,
            deployment=chat_deployment,
            temperature=temperature,
        )

    def retrieval_node(state: WorkflowState) -> WorkflowState:
        return retrieval_agent(
            state,
            client=client,
            embedding_deployment=embedding_deployment,
            retrieval_index_rows=retrieval_index_rows,
            top_k=top_k,
        )

    def recommendation_node(state: WorkflowState) -> WorkflowState:
        return recommendation_report_agent(
            state,
            client=client,
            deployment=chat_deployment,
            temperature=temperature,
        )

    graph_builder = StateGraph(WorkflowState)

    graph_builder.add_node("route_issue", route_issue_agent)
    graph_builder.add_node("summary_rootcause", summary_node)
    graph_builder.add_node("impact_rank", impact_ranking_agent)
    graph_builder.add_node("retrieve_context", retrieval_node)
    graph_builder.add_node("recommendation_report", recommendation_node)

    graph_builder.add_edge(START, "route_issue")
    graph_builder.add_edge("route_issue", "summary_rootcause")
    graph_builder.add_edge("summary_rootcause", "impact_rank")
    graph_builder.add_edge("impact_rank", "retrieve_context")
    graph_builder.add_edge("retrieve_context", "recommendation_report")
    graph_builder.add_edge("recommendation_report", END)

    return graph_builder.compile()