import streamlit as st
from web_agent import web_report_generator,search_node,web_evaluate_report,web_optimize_report,route_evaluation,ResearchState
from langgraph.graph import StateGraph,START,END
from youtube_agent import YoutubeAgentState,get_video_transcript,yt_report_generator,yt_evaluate_report,yt_optimize_report

def build_web_agent():
    graph=StateGraph(ResearchState)

    graph.add_node('search_node',search_node)
    graph.add_node('report_generator',web_report_generator)
    graph.add_node('evaluate_report',web_evaluate_report)
    graph.add_node('optimize_report',web_optimize_report)

    graph.add_edge(START,'search_node')
    graph.add_edge('search_node','report_generator')
    graph.add_edge('report_generator','evaluate_report')
    graph.add_conditional_edges('evaluate_report',route_evaluation,{'Approved':END,'Needs_Improvements':'optimize_report'})
    graph.add_edge('optimize_report','evaluate_report')

    research_agent=graph.compile()

    return research_agent

def build_yt_agent():

    graph = StateGraph(YoutubeAgentState)

    graph.add_node("get_video_transcript",get_video_transcript)
    graph.add_node("report_generator",yt_report_generator)
    graph.add_node("evaluate_report",yt_evaluate_report)
    graph.add_node("optimize_report",yt_optimize_report)

    graph.add_edge(START,"get_video_transcript")
    graph.add_edge("get_video_transcript","report_generator")
    graph.add_edge("report_generator","evaluate_report")
    graph.add_conditional_edges("evaluate_report",route_evaluation,
        {"Approved": END,"Needs_Improvements": "optimize_report"}
    )
    graph.add_edge("optimize_report","evaluate_report")
    
    youtube_research_agent = graph.compile()
    return youtube_research_agent


st.set_page_config('Research Agent',initial_sidebar_state='expanded')
st.title("AI Research Agent")
st.markdown("It is AI powered Research Agent which generates detailed Report on the provided Topic")

research_type=st.sidebar.selectbox("Choose Agent",['Web Research Agent','Youtube Research Agent'])

topic=st.sidebar.text_input("Enter the topic to research on :")
if st.sidebar.button("Start Research",type='primary'):
    if research_type == "Web Research Agent":
        agent = build_web_agent()
        response = agent.invoke({
            "topic": topic,
            "iterations": 0,
            "max_iterations": 5,
            "report_history": [],
            "feedback_history": []
        })
        st.markdown(response["report"])
        st.subheader("Sources")
        for i, url in enumerate(response["urls"], start=1):
            st.markdown(f"{i}. [{url}]({url})")

    else:
        agent = build_yt_agent()
        response = agent.invoke({
            "topic": topic
        })
        st.markdown(response["final_report"])
        st.subheader("Retrieved Videos")
        for url in response["youtube_urls"]:
            st.video(url,width=500)

    
