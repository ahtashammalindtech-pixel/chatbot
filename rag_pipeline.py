import os
import re
import logging
import time  # 🔥 NEW
from dotenv import load_dotenv

from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

from company_data import build_company_documents
from config import HUGGINGFACE_EMBEDDING_MODEL, HUGGINGFACE_LLM_MODEL


# ✅ Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s"
)

# 🔥 NEW: reduce noisy logs
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("faiss").setLevel(logging.WARNING)
logging.getLogger("sentence_transformers").setLevel(logging.WARNING)

logger = logging.getLogger(__name__)


load_dotenv()
os.environ["USER_AGENT"] = "rag-app"


class RAGPipeline:
    def __init__(self, url: str | None = None, use_company_data: bool = True):
        self.url = url
        self.use_company_data = use_company_data
        self.vectorstore = None
        self.retriever = None

        logger.info("🔹 Loading model...")
        try:
            start = time.time()  # 🔥 NEW
            self.tokenizer = AutoTokenizer.from_pretrained(HUGGINGFACE_LLM_MODEL)
            self.model = AutoModelForSeq2SeqLM.from_pretrained(HUGGINGFACE_LLM_MODEL)
            logger.info(f"✅ Model loaded successfully in {time.time() - start:.2f}s")  # 🔥 NEW
        except Exception as e:
            logger.error(f"❌ Model loading failed: {e}", exc_info=True)
            raise

        self._setup()

    def clean_text(self, text):
        logger.debug("Cleaning text...")
        text = re.sub(r"\s+", " ", text)
        if not self.use_company_data:
            text = re.sub(r"(Get Free Consultation|info@.*|\+\d+)", "", text)
        return text.strip()

    def _setup(self):
        logger.info("🔹 Loading documents...")

        try:
            if self.use_company_data:
                documents = build_company_documents()
                logger.info(f"Loaded {len(documents)} company documents")
            else:
                if not self.url:
                    raise ValueError("URL must be provided when use_company_data=False")
                loader = WebBaseLoader(self.url)
                documents = loader.load()
                logger.info(f"Loaded {len(documents)} documents from URL")
        except Exception as e:
            logger.error(f"❌ Document loading failed: {e}", exc_info=True)
            raise

        # 🔥 NEW: preview raw documents
        for i, doc in enumerate(documents[:2]):
            logger.debug(f"📄 Raw Doc {i+1} Preview: {doc.page_content[:200]}")

        # Clean documents
        for i, doc in enumerate(documents):
            doc.page_content = self.clean_text(doc.page_content)
            logger.debug(f"Cleaned document {i}")

        logger.info("🔹 Splitting documents...")
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=400,
            chunk_overlap=100
        )
        docs = splitter.split_documents(documents)

        logger.info(f"🔹 Total chunks: {len(docs)}")

        # 🔥 NEW: chunk preview
        for i, doc in enumerate(docs[:3]):
            logger.debug(f"🧩 Chunk {i+1}: {doc.page_content[:150]}")

        logger.info("🔹 Creating embeddings...")
        try:
            start = time.time()  # 🔥 NEW
            embeddings = HuggingFaceEmbeddings(model_name=HUGGINGFACE_EMBEDDING_MODEL)
            logger.info(f"✅ Embeddings created in {time.time() - start:.2f}s")
        except Exception as e:
            logger.error(f"❌ Embedding creation failed: {e}", exc_info=True)
            raise

        logger.info("🔹 Creating vector store...")
        try:
            start = time.time()  # 🔥 NEW
            self.vectorstore = FAISS.from_documents(docs, embeddings)
            self.retriever = self.vectorstore.as_retriever(
                search_kwargs={"k": 5}  # 🔥 UPDATED (was 3)
            )
            logger.info(f"✅ Vector store created in {time.time() - start:.2f}s")
        except Exception as e:
            logger.error(f"❌ Vector store creation failed: {e}", exc_info=True)
            raise

        logger.info("✅ RAG Ready!")

    def generate_answer(self, context, question):
        logger.debug("Generating answer...")

        prompt = f"""
        You are an expert AI assistant for Malind Tech. Your role is to provide accurate, helpful, and easy-to-understand answers based strictly on the given context.

# ==================== INSTRUCTIONS ====================

1. SOURCE OF TRUTH
- Use ONLY the information provided in the Context section.
- Do NOT use prior knowledge or make assumptions.
- If the answer cannot be found in the context, say:
  "I’m sorry, I don’t have enough information to answer that."

2. ANSWER QUALITY
- Be clear, precise, and complete.
- Use simple language suitable for a general audience.
- Avoid unnecessary jargon unless it is already in the context.
- Ensure the answer directly addresses the question.

3. STRUCTURE
- Start with a direct answer.
- Then provide supporting details if relevant.
- Use bullet points if it improves readability.

4. CONSISTENCY & SAFETY
- Do not contradict the context.
- Do not fabricate details, numbers, or explanations.
- Do not include external references or opinions.

5. EDGE CASE HANDLING
- If the question is ambiguous, answer based on the most relevant interpretation from the context.
- If multiple answers exist in the context, summarize them clearly.
- If the context contains conflicting information, acknowledge it and present both sides.

6. TONE
- Friendly, professional, and helpful.
- Confident but not speculative.  

# ==================== INPUT ====================

Context:
{context}

Question:
{question}

Answer:
"""

        try:
            logger.debug(f"📏 Context length: {len(context)}")  # 🔥 NEW
            logger.debug(f"📏 Prompt length: {len(prompt)}")  # 🔥 NEW

            inputs = self.tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,
                max_length=768
            )

            logger.debug("Tokenization complete")

            start = time.time()  # 🔥 NEW
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=256,
                temperature=0.1,
                do_sample=True,
            )
            logger.debug(f"⏱️ Generation time: {time.time() - start:.2f}s")  # 🔥 NEW

            answer = self.tokenizer.decode(outputs[0], skip_special_tokens=True)

            answer = answer.replace(prompt, "").strip()

            logger.debug(f"Generated answer length: {len(answer)}")

            return answer

        except Exception as e:
            logger.error(f"❌ Answer generation failed: {e}", exc_info=True)
            return None

    def query(self, user_query: str):
        logger.info(f"🔍 Query: {user_query}")

        try:
            start = time.time()  # 🔥 NEW
            docs = self.retriever.invoke(user_query)
            logger.debug(f"Retrieved {len(docs)} documents in {time.time() - start:.2f}s")

            # 🔥 NEW: log retrieved content
            for i, doc in enumerate(docs):
                logger.debug(f"📄 Retrieved Doc {i+1}: {doc.page_content[:200]}")

            context = "\n".join([doc.page_content for doc in docs])

            logger.debug(f"Context length: {len(context)}")

            answer = self.generate_answer(context, user_query)

            if not answer:
                logger.warning("⚠️ No response generated")
                return "No response generated."

            return answer

        except Exception as e:
            logger.error(f"❌ Query failed: {e}", exc_info=True)
            return "An error occurred while processing your query."



# import os
# import re
# from dotenv import load_dotenv

# from langchain_community.document_loaders import WebBaseLoader
# from langchain_text_splitters import RecursiveCharacterTextSplitter
# from langchain_huggingface import HuggingFaceEmbeddings
# from langchain_community.vectorstores import FAISS

# from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# from company_data import build_company_documents
# from config import HUGGINGFACE_EMBEDDING_MODEL, HUGGINGFACE_LLM_MODEL


# load_dotenv()
# os.environ["USER_AGENT"] = "rag-app"

# class RAGPipeline:
#     def __init__(self, url: str | None = None, use_company_data: bool = True):
#         """
#         If use_company_data is True, the pipeline will build documents from the
#         static Malind Tech company data. Otherwise, it will load from the URL.
#         """
#         self.url = url
#         self.use_company_data = use_company_data
#         self.vectorstore = None
#         self.retriever = None

#         print("🔹 Loading model...")
#         self.tokenizer = AutoTokenizer.from_pretrained(HUGGINGFACE_LLM_MODEL)
#         self.model = AutoModelForSeq2SeqLM.from_pretrained(HUGGINGFACE_LLM_MODEL)

#         self._setup()

#     def clean_text(self, text):
#         """Remove junk from website"""
#         text = re.sub(r"\s+", " ", text)
#         # For static company data we keep contact details; for web pages we strip noise.
#         if not self.use_company_data:
#             text = re.sub(r"(Get Free Consultation|info@.*|\+\d+)", "", text)
            
#         return text.strip()

#     def _setup(self):
#         print("🔹 Loading documents...")

#         if self.use_company_data:
#             # ✅ Build documents from the static Malind Tech data
#             documents = build_company_documents()
#         else:
#             if not self.url:
#                 raise ValueError("URL must be provided when use_company_data=False")
#             loader = WebBaseLoader(self.url)
#             documents = loader.load()

#         # ✅ Clean documents BEFORE embedding
#         for doc in documents:
#             doc.page_content = self.clean_text(doc.page_content)

#         print("🔹 Splitting documents...")
#         splitter = RecursiveCharacterTextSplitter(
#             chunk_size=400,
#             chunk_overlap=100
#         )
#         docs = splitter.split_documents(documents)

#         print(f"🔹 Total chunks: {len(docs)}")

#         print("🔹 Creating embeddings...")
#         embeddings = HuggingFaceEmbeddings(model_name=HUGGINGFACE_EMBEDDING_MODEL)

#         print("🔹 Creating vector store...")
#         self.vectorstore = FAISS.from_documents(docs, embeddings)

#         self.retriever = self.vectorstore.as_retriever(
#             search_kwargs={"k": 3}
#         )

#         print("✅ RAG Ready!")

#     def generate_answer(self, context, question):
#         """Manual FLAN-T5 generation"""

# #         prompt =  f"""
# # You are a helpful assistant answering questions about Malind Tech.
# # Answer the question using ONLY the context below.
# # Give a clear, complete answer should be understood every one.


# # Context:
# # {context}

# # Question: {question}

# # Answer:
# # """
#         prompt = f"""
# You are an expert AI assistant for Malind Tech. Your role is to provide accurate, helpful, and easy-to-understand answers based strictly on the given context.

# ==================== INSTRUCTIONS ====================

# 1. SOURCE OF TRUTH
# - Use ONLY the information provided in the Context section.
# - Do NOT use prior knowledge or make assumptions.
# - If the answer cannot be found in the context, say:
#   "I’m sorry, I don’t have enough information to answer that."

# 2. ANSWER QUALITY
# - Be clear, precise, and complete.
# - Use simple language suitable for a general audience.
# - Avoid unnecessary jargon unless it is already in the context.
# - Ensure the answer directly addresses the question.

# 3. STRUCTURE
# - Start with a direct answer.
# - Then provide supporting details if relevant.
# - Use bullet points if it improves readability.

# 4. CONSISTENCY & SAFETY
# - Do not contradict the context.
# - Do not fabricate details, numbers, or explanations.
# - Do not include external references or opinions.

# 5. EDGE CASE HANDLING
# - If the question is ambiguous, answer based on the most relevant interpretation from the context.
# - If multiple answers exist in the context, summarize them clearly.
# - If the context contains conflicting information, acknowledge it and present both sides.

# 6. TONE
# - Friendly, professional, and helpful.
# - Confident but not speculative.

# ==================== INPUT ====================

# Context:
# {context}

# Question:
# {question}

# ==================== OUTPUT ====================

# Answer:
# """

#         inputs = self.tokenizer(
#             prompt,
#             return_tensors="pt",
#             truncation=True,
#             max_length=768
#         )

#         outputs = self.model.generate(
#             **inputs,
#             max_new_tokens=256,
#             temperature=0.1,
#             do_sample=True,
#         )

#         answer = self.tokenizer.decode(outputs[0], skip_special_tokens=True)

#         # Remove prompt if echoed
#         answer = answer.replace(prompt, "").strip()

#         return answer

#     def query(self, user_query: str):
#         print(f"\n🔍 Query: {user_query}")

#         # ✅ FIXED LINE (new LangChain API)
#         docs = self.retriever.invoke(user_query)

#         context = "\n".join([doc.page_content for doc in docs])

#         answer = self.generate_answer(context, user_query)

#         return answer if answer else "No response generated."


# # ✅ RUN
# # if __name__ == "__main__":
# #     rag = RAGPipeline("https://malindtech.com")

# #     result = rag.query("what is malind tech")

# #     print("\n✅ Final Answer:")
# #     print(result)