import whisper
from langchain_openai import OpenAI
from langchain.agents import initialize_agent
from langchain_community.agent_toolkits import ZapierToolkit
from langchain_community.utilities.zapier import ZapierNLAWrapper
import os

# get from https://platform.openai.com/
os.environ["OPENAI_API_KEY"] = "ssk-proj-qF39H93RVSBH89pe573856udfgncfbaaw4ue5e5o7fykxrtse4ue6idtu3tlKdT3BlbkFJhjxI4NcEUbUyER1_aCvn7MhcaGieG_LSAsrX-yTjwLmkbFZH4odK_V0598x-v5SKmiNB0xBDcA"

# get from https://nla.zapier.com/credentials/
os.environ["ZAPIER_NLA_API_KEY"] = "sk-ak-SgWYn2526dfsrhsr5yw5okXzuYF6"


def email_summary(file):


    # large language model
    llm = OpenAI(temperature=0)

    # Initializing zapier
    zapier = ZapierNLAWrapper()
    toolkit = ZapierToolkit.from_zapier_nla_wrapper(zapier)


    # The agent used here is a "zero-shot-react-description" agent. 
    # Zero-shot means the agent functions on the current action only — it has no memory. 
    # It uses the ReAct framework to decide which tool to use, based solely on the tool's description.
    agent = initialize_agent(
    tools=toolkit.tools,   # ✅ use .tools, NOT .get_tools()
    llm=llm,
    agent_type="zero-shot-react-description",
    verbose=True
)


    # specify a model, here its BASE
    model = whisper.load_model("base")


    # transcribe audio file
    result = model.transcribe(file)
    print(result["text"])

    # Send email using zapier
    agent.run("Send an Email to test@gmail.com via gmail summarizing the following text provided below : "+result["text"])


