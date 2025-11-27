# 🏥⚖️ Healthcare Legal Compliance Chatbot

A web-based chatbot that helps healthcare professionals and organizations understand and comply with healthcare regulations and legal requirements.

## ✨ Features

- 📋 **Compliance Information Retrieval**: Get detailed compliance information based on profession, industry, and business type
- ❓ **Legal Q&A**: Ask questions about healthcare legal matters and get relevant answers
- 🤖 **RAG-powered Responses**: Utilizes Retrieval-Augmented Generation for accurate and up-to-date information
- 🔄 **Multi-LLM Support**: Works with both OpenAI and Groq LLM providers
- 🖥️ **User-friendly Web Interface**: Simple and intuitive web interface for easy interaction

## 📋 Prerequisites

- Python 3.8 or higher
- pip (Python package manager)
- API keys for either OpenAI or Groq (depending on your preferred LLM provider)

## 🛠️ Installation

1. 📥 Clone the repository:
   ```bash
   git clone <repository-url>
   cd new-legal
   ```

2. 🏗️ Create a virtual environment (recommended):
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. 📦 Install the required packages:
   ```bash
   pip install -r requirements.txt
   ```

4. 🔑 Create a `.env` file in the project root and add your API keys:
   ```
   # For OpenAI
   OPENAI_API_KEY=your_openai_api_key
   OPENAI_MODEL=gpt-4o-mini
   
   # OR for Groq
   # GROQ_API_KEY=your_groq_api_key
   # GROQ_MODEL=llama-3.1-8b-instant
   
   # Set the provider (openai or groq)
   LLM_PROVIDER=openai
   ```

## 🚀 Usage

1. 🚀 Start the Flask development server:
   ```bash
   python app.py
   ```

2. 🌐 Open your web browser and navigate to:
   ```
   http://localhost:5000
   ```

3. 💡 Use the web interface to:
   - 🔍 Search for compliance information by profession, industry, and business type
   - ❓ Ask legal questions about healthcare regulations
   - 📚 Get detailed legal information and citations

## 🔌 API Endpoints

The application provides the following API endpoints:

- 🌐 `GET /` - Main web interface
- 📋 `POST /api/compliance` - Get compliance information
- 💬 `POST /api/chat` - Chat with the legal assistant
- 🔄 `OPTIONS /api/*` - CORS preflight requests

## 📁 Project Structure

```
.
├── app.py                 # Main Flask application
├── requirements.txt       # Python dependencies
├── .env                  # Environment variables (create this file)
├── static/               # Static files (CSS, JavaScript)
│   ├── app.js            # Frontend JavaScript
│   └── styles.css        # Stylesheet
├── templates/            # HTML templates
│   └── index.html        # Main web interface
├── Enhanced_Healthcare_Legal_Compliance_Dataset.csv  # Compliance dataset
└── Healthcare_Legal_Chatbot_10000.csv               # Q&A dataset
```

## ⚙️ Configuration

You can configure the application by setting the following environment variables:

- 🤖 `LLM_PROVIDER`: Choose between 'openai' or 'groq'
- 🔑 `OPENAI_API_KEY`: Your OpenAI API key (if using OpenAI)
- ⚙️ `OPENAI_MODEL`: OpenAI model to use (default: 'gpt-4o-mini')
- 🔑 `GROQ_API_KEY`: Your Groq API key (if using Groq)
- ⚙️ `GROQ_MODEL`: Groq model to use (default: 'llama-3.1-8b-instant')

## 📜 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- 🛠️ Built with Flask and modern web technologies
- 🔍 Utilizes Sentence Transformers for semantic search
- ⚡ Powered by state-of-the-art language models from OpenAI and Groq
