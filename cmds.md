python3.11 -m venv venv
source venv/bin/activate

pip install ibm-watsonx-ai==1.4.7 pydantic==2.12.4

pip install -q torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -q langchain==0.3.27 langchain-community==0.3.31 langchain-chroma==0.2.6
pip install -q sentence-transformers==2.7.0 transformers pillow numpy

pip install fastmcp==3.1.0

pip install fastmcp==3.1.0 anthropic==0.84.0 mcp==1.25.0