from langchain.agents import create_agent
from langchain.messages import HumanMessage, SystemMessage
from langchain_community.tools import DuckDuckGoSearchRun
from langgraph.checkpoint.memory import InMemorySaver
from enum import Enum

from src.models import standard_model
from src.tools import weather_difference
from src.middleware import user_role_prompt, Context

BASIC_SYSTEM_PROMPT = SystemMessage(content="You are a helpful assistant.")
checkpointer = InMemorySaver()  
search = DuckDuckGoSearchRun()

def example_simple_conversation():
    '''
    Example of a simple conversation with an agent without memory or tools. 
    '''
    print("Creating agent...")
    agent = create_agent(standard_model, 
                         system_prompt=BASIC_SYSTEM_PROMPT)

    response = agent.invoke({"messages": [HumanMessage(content="What is the capital of France?")]})
    print(response['messages'][-1].content)

    response = agent.invoke({"messages": [HumanMessage(content="What is the current temperature there?")]})
    print(response['messages'][-1].content)


def example_conversation_with_memory():
    '''
    Example of a conversation with an agent that has memory. 
    The agent should remember the previous question and answer about the capital of France when asked about the temperature.
    '''
    print("Creating agent...")
    agent = create_agent(standard_model, 
                         system_prompt=BASIC_SYSTEM_PROMPT, 
                         checkpointer=checkpointer)

    config = {"configurable": {"thread_id": "1"}}

    response = agent.invoke({"messages": [HumanMessage(content="What is the capital of France?")]}, config=config)
    print(response['messages'][-1].content)

    response = agent.invoke({"messages": [HumanMessage(content="What is the current temperature there?")]}, config=config)
    print(response['messages'][-1].content)


def example_conversation_with_build_in_tools():
    '''
    Example of a conversation with an agent that has access to tools. 
    The agent should use the DuckDuckGoSearchRun tool to find the current temperature in Paris after being asked about it.
    '''
    print("Creating agent...")
    agent = create_agent(standard_model, 
                         tools=[search.as_tool()], 
                         system_prompt=BASIC_SYSTEM_PROMPT, 
                         checkpointer=checkpointer)

    config = {"configurable": {"thread_id": "1"}}

    response = agent.invoke({"messages": [HumanMessage(content="What is the capital of France?")]}, config=config)
    print(response['messages'][-1].content)

    response = agent.invoke({"messages": [HumanMessage(content="What is the current temperature there?")]}, config=config)
    print(response['messages'][-1].content)


def example_conversation_with_custom_tools():
    '''
    Example of a conversation with an agent that has access to custom tools. 
    The agent should use the weather_difference tool to compare the current temperature in Paris with the temperature in Warsaw.
    '''
    agent = create_agent(standard_model, 
                         tools=[search.as_tool(), weather_difference], 
                         system_prompt=BASIC_SYSTEM_PROMPT,
                         checkpointer=checkpointer)

    config = {"configurable": {"thread_id": "1"}}

    response = agent.invoke({"messages": [HumanMessage(content="What is the capital of France?")]}, config=config)
    print(response['messages'][-1].content)

    response = agent.invoke({"messages": [HumanMessage(content="What is the current temperature there compared to Warsaw?")]}, config=config)
    print(response['messages'][-1].content)


def example_conversation_with_dynamic_prompt():
    '''
    Example of a conversation with an agent that has a dynamic system prompt based on the user's role. 
    The agent should provide more detailed responses for advanced users and simpler explanations for beginners.
    '''
    print("Creating agent...")
    first_agent = create_agent(standard_model, 
                               tools=[search.as_tool()], 
                               system_prompt=BASIC_SYSTEM_PROMPT, 
                               context_schema=Context, 
                               middleware=[user_role_prompt])

    config = {"configurable": {"thread_id": "1"}}

    response = first_agent.invoke({"messages": [HumanMessage(content="Give information about American stock market")]},  
                                  context={"user_role": "beginner"})
    print(response['messages'][-1].content)


class ExampleSelector(Enum):
    SIMPLE = "simple_conversation"
    MEMORY = "conversation_with_memory"
    BUILT_IN_TOOLS = "conversation_with_built_in_tools"
    CUSTOM_TOOLS = "conversation_with_custom_tools"
    DYNAMIC_PROMPT = "conversation_with_dynamic_prompt"

def run_example(example: ExampleSelector):
    if example == ExampleSelector.SIMPLE:
        example_simple_conversation()
    elif example == ExampleSelector.MEMORY:
        example_conversation_with_memory()
    elif example == ExampleSelector.BUILT_IN_TOOLS:
        example_conversation_with_build_in_tools()
    elif example == ExampleSelector.CUSTOM_TOOLS:
        example_conversation_with_custom_tools()
    elif example == ExampleSelector.DYNAMIC_PROMPT:
        example_conversation_with_dynamic_prompt()