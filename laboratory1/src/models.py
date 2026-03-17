from langchain_openai import ChatOpenAI

standard_model = ChatOpenAI(
    model="gpt-5.1",
    temperature=0.5,
    timeout=30
)