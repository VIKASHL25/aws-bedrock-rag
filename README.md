# IntelFlow – PDF Intelligence

IntelFlow is a Streamlit-based application that leverages AWS Bedrock and LangChain to enable interactive chat with your PDF documents. It uses Retrieval-Augmented Generation (RAG) to provide accurate answers based on the content of your uploaded files.

## Features

- **PDF Ingestion**: Upload multiple PDF documents.
- **Vector Embeddings**: Uses **Amazon Titan Text Embeddings v2** to create vector representations of your documents.
- **Vector Store**: Stores embeddings locally using **FAISS** for efficient similarity search.
- **Multi-Model Support**: Ask questions using:
  - **Anthropic Claude 3 Haiku**
  - **Meta Llama 3 (8B Instruct)**
- **Interactive UI**: Built with Streamlit for a user-friendly experience.

## Prerequisites

- Python 3.10+
- AWS Account with access to Bedrock models (Titan Embeddings, Claude 3, Llama 3).
- AWS CLI configured with appropriate permissions.

## Setup

1. **Clone the repository** (if applicable).

2. **Install Dependencies**:
   Ensure you have the required Python packages installed:
   ```bash
   pip install boto3 streamlit langchain-aws langchain-community langchain-text-splitters faiss-cpu
   ```

3. **AWS Configuration**:
   The application uses `boto3`, which looks for credentials in your environment. Ensure you have configured your AWS credentials:
   ```bash
   aws configure
   ```
   *Region used in code: `us-east-1`*

## Usage

1. Run the Streamlit application:
   ```bash
   streamlit run app.py
   ```

2. **Upload PDFs**:
   - Use the sidebar to upload one or more PDF files.
   - Click **Create / Update Vector Store** to process the documents.

3. **Ask Questions**:
   - Enter your query in the text input box.
   - Click **Claude Output** or **Llama3 Output** to generate an answer using your preferred model.

## Project Structure

- `app.py`: Main application script containing the Streamlit UI and logic.
- `faiss_index/`: Local directory where the vector store is saved (ignored in git).
