# 🤖 Customer Support AI Agent

An AI-powered customer support agent that understands customer questions, finds relevant support information, and provides helpful responses.

The agent uses **Google Gemini, RAG, BM25 retrieval, and tool calling** to handle customer support requests.

## 🚀 How It Works

```text
Customer
   ↓
Streamlit
   ↓
AI Agent
   ↓
Router
   ↓
SOP Retrieval
   ↓
Planner
   ↓
Tools
   ↓
Gemini
   ↓
Response
```

The agent first understands the customer's request, identifies the type of support needed, retrieves relevant company SOP information, and uses available tools when required.

## 🛠️ Technologies

* Python
* Google Gemini
* Generative AI
* Agentic AI
* RAG
* BM25
* Function Calling / Tool Calling
* Streamlit
* Git & GitHub

## 🤖 Main Components

### 1. Router

Identifies the type of customer request.

Examples:

* Payment issues
* Delivery issues
* Returns
* Product availability
* Account/login problems
* Customer complaints

### 2. SOP Retriever

Uses **BM25 retrieval** to find relevant information from customer-support SOP documents.

### 3. Planner

Uses Gemini to determine what actions are required to handle the customer's request.

### 4. Tools

The agent can use predefined Python tools to perform support-related actions.

### 5. AI Agent

Combines the routing, retrieval, planning, tools, and Gemini to generate the final response.

## 📚 Knowledge Base

The project uses customer-support SOP documents covering different support scenarios.

The agent retrieves relevant SOP information before generating its response.

## 💬 Example Questions

```text
I was charged twice for my order.

Where is my package?

I want to return these shoes.

Is the blue wireless headphone in stock?

I can't log into my account.

I've called three times and nobody is helping me.
```

## 🎯 Key Features

* Natural-language customer support
* AI-powered request routing
* SOP retrieval using BM25
* RAG-based responses
* AI planning
* Tool/function calling
* Conversation handling
* Streamlit chat interface

## 📁 Project Structure

```text
Customer-Support-AI-Agent/
│
├── agent.py
├── app.py
├── router.py
├── retriever.py
├── planner.py
├── tools.py
├── requirements.txt
│
└── data/
    └── sops/
        ├── SOP files
        └── ...
```

## ▶️ Run Locally

Install the dependencies:

```bash
pip install -r requirements.txt
```

Set your Gemini API key:

```text
GEMINI_API_KEY=your_api_key
```

Run the application:

```bash
python -m streamlit run app.py
```

## 🔮 Future Improvements

* Integration with real customer databases
* Real order management systems
* Authentication
* More support tools
* Advanced observability
* Production deployment

## 👨‍💻 Author

**Satish Kumar**

AI / GenAI Developer

Interested in building AI agents and intelligent applications using Python, Gemini, RAG, and modern Generative AI technologies.
