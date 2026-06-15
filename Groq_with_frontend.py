import streamlit as st
from langchain_groq import ChatGroq
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
import os
from dotenv import load_dotenv


# Load Environment Variables
load_dotenv()

# LangSmith Tracking

os.environ["GROQ_API_KEY"] =os.getenv("GROQ_API_KEY")
os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_PROJECT"]=os.getenv("LANGCHAIN_PROJECT")

# Prompt Template

prompt=ChatPromptTemplate.from_messages(
[
    ("system", "You are a helpful assistant.Please response to the user"),

    ("user", "Question: {question}"),
]
)

# Function to generate response
def generate_response(question,model_name,temperature,max_tokens):

    llm = ChatGroq(
        model=model_name,
        groq_api_key=os.getenv("GROQ_API_KEY"),
        temperature=temperature,
        max_tokens=max_tokens,
    )
    output_parser = StrOutputParser()
    chain=prompt|llm|output_parser
    answer=chain.invoke({"question": question})
    return answer

#Streamlit UI

st.title("Q&A chatbot with Groq")

# Sidebar

st.sidebar.title("Settings")

# Select this Groq Models

model_name=st.sidebar.selectbox(
    "Select Groq model",
    [
        "llama-3.3-70b-versatile",
        "llama-3.1-8b-instant",
        # "groq/compound-min"
    ]
)

# Parameters

temperature=st.sidebar.slider(
    "Temperature",
    min_value=0.0,
    max_value=2.0,
    value=0.7
)

# Max token

max_token=st.sidebar.slider(
    "Max Tokens",
    min_value=50,
    max_value=1000,
    value=300
)

# User input

st.write("Go ahead and ask any question")

user_input=st.text_input("You:")

if user_input:
    response=generate_response(
        user_input,model_name,temperature,max_token
    )

    st.write(response)

else:
    st.write("Please provide user input")