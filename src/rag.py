from langchain_community.embeddings import HuggingFaceBgeEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_chroma import Chroma
from langchain_community.document_loaders import DirectoryLoader, TextLoader, PyPDFLoader, UnstructuredWordDocumentLoader
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import ChatOpenAI
import os
import logging
from typing import Optional, Dict, Any, Union
import glob
import yaml

logger = logging.getLogger(__name__)

prompt_template = """请根据以下上下文回答最后的问题。如果你不知道答案，请直接说不知道，切勿编造答案。回答应简洁明了，最多使用三句话，确保直接针对问题，并鼓励提问者提出更多问题。

{context}

问题：{question}

有帮助的答案："""

class Rag:
    _instance = None

    def __new__(cls, config: Optional[Union[Dict[str, Any], str]] = None) -> 'Rag':
        if cls._instance is None:
            cls._instance = super(Rag, cls).__new__(cls)
            # 🚀 在创建实例时立即初始化，而不是延迟到第一次查询
            if config is not None:
                cls._instance.init(config)
        return cls._instance

    def init(self, config: Union[Dict[str, Any], str]) -> None:
        try:
            logger.info("🚀 Robot启动时立即初始化RAG系统...")
            
            # 如果config是字符串（配置文件路径），则读取配置文件
            if isinstance(config, str):
                with open(config, 'r', encoding='utf-8') as f:
                    config_dict = yaml.safe_load(f)['Rag']
            else:
                config_dict = config
            
            # Set default values for required config parameters
            self.doc_path = config_dict.get("doc_path", "documents/")
            self.emb_model = config_dict.get("emb_model", "BAAI/bge-small-zh")
            self.model_name = config_dict.get("model_name", "deepseek-chat")
            self.base_url = config_dict.get("url", "https://api.deepseek.com")
            self.api_key = config_dict.get("api_key", "")

            # Initialize prompt template
            self.template = prompt_template
            self.custom_rag_prompt = PromptTemplate.from_template(self.template)

            # Initialize LLM
            self.llm = ChatOpenAI(
                model=self.model_name,
                base_url=self.base_url,
                api_key=self.api_key,
                temperature=0.7
            )

            # Check if document directory exists
            if not os.path.exists(self.doc_path):
                logger.warning(f"Document directory does not exist: {self.doc_path}")
                os.makedirs(self.doc_path, exist_ok=True)

            # 加载和处理文档（恢复简洁方式）
            documents = []
            
            # Load markdown files
            md_loader = DirectoryLoader(
                self.doc_path,
                glob="**/*.md",
                loader_cls=TextLoader
            )
            md_documents = md_loader.load()
            documents.extend(md_documents)
            
            # Load PDF files
            pdf_files = glob.glob(os.path.join(self.doc_path, "**/*.pdf"), recursive=True)
            for pdf_file in pdf_files:
                try:
                    pdf_loader = PyPDFLoader(pdf_file)
                    pdf_docs = pdf_loader.load()
                    documents.extend(pdf_docs)
                    logger.info(f"Successfully loaded PDF: {os.path.basename(pdf_file)}")
                except Exception as e:
                    logger.warning(f"Failed to load PDF {pdf_file}: {e}")
            
            # Load text files
            txt_files = glob.glob(os.path.join(self.doc_path, "**/*.txt"), recursive=True)
            for txt_file in txt_files:
                try:
                    txt_loader = TextLoader(txt_file)
                    txt_docs = txt_loader.load()
                    documents.extend(txt_docs)
                    logger.info(f"Successfully loaded TXT: {os.path.basename(txt_file)}")
                except Exception as e:
                    logger.warning(f"Failed to load TXT {txt_file}: {e}")
            
            logger.info(f"Total documents loaded: {len(documents)}")
            
            if not documents:
                logger.warning("No documents found in the specified directory")
                self.rag_chain = None
                return

            # Split documents
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=1000,
                chunk_overlap=200
            )
            splits = text_splitter.split_documents(documents)

            # Initialize embedding model
            model_kwargs = {'device': 'cpu'}
            encode_kwargs = {'normalize_embeddings': True}
            embedding_model = HuggingFaceBgeEmbeddings(
                model_name=self.emb_model,
                model_kwargs=model_kwargs,
                encode_kwargs=encode_kwargs
            )

            # 🚀 Robot启动时就创建向量库（持久化模式，恢复您原来的工作方式）
            logger.info("🔍 构建向量索引...")
            
            # 初始化向量存储（恢复到您原来的持久化方式）
            persist_directory = "chroma_db"
            if os.path.exists(persist_directory):
                import shutil
                shutil.rmtree(persist_directory)
                logger.info("清理现有的Chroma数据库")

            self.vectorstore = Chroma.from_documents(
                documents=splits,
                embedding=embedding_model,
                persist_directory=persist_directory
            )
            logger.info("✅ 向量库创建成功")

            # Create retriever
            self.retriever = self.vectorstore.as_retriever(
                search_type="similarity",
                search_kwargs={"k": 3}
            )

            # Create RAG chain
            self.rag_chain = (
                {"context": self.retriever | self._format_docs, "question": RunnablePassthrough()}
                | self.custom_rag_prompt
                | self.llm
                | StrOutputParser()
            )

            logger.info("RAG system initialized successfully")

        except Exception as e:
            logger.error(f"Failed to initialize RAG system: {str(e)}")
            self.rag_chain = None

    def _format_docs(self, docs: list) -> str:
        """Format retrieved documents for the prompt."""
        return "\n\n".join(doc.page_content for doc in docs)



    def query(self, query: str) -> str:
        """查询RAG系统"""
        try:
            if self.rag_chain is None:
                return "RAG system is not properly initialized. Please check the document directory and configuration."
            
            result = self.rag_chain.invoke(query)
            return f"帮你找到: {query} 相关的信息，" + str(result)
                
        except Exception as e:
            logger.error(f"Error during RAG query: {str(e)}")
            return f"抱歉，搜索文档时出现错误：{str(e)}"

    def is_ready(self) -> bool:
        """检查RAG系统是否已准备就绪"""
        return hasattr(self, 'rag_chain') and self.rag_chain is not None


if __name__ == "__main__":
    # 测试代码
    config_path = "../config/config.yaml"
    rag_instance = Rag(config_path)
    