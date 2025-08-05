from prefect import task, flow
import os
import shutil
import re
import uuid
import pandas as pd
from sqlalchemy import create_engine, text
from langchain_community.document_loaders import DataFrameLoader, WebBaseLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader

import logging
logging.getLogger("prefect").setLevel(logging.WARNING)

######################################################################
# Flow 1: Extract from PAIR_ResumeData.csv
######################################################################

@task
def resumeloader():
    df = pd.read_csv("data/PAIR_ResumeData.csv")
    print(f"DataFrame loaded with {len(df.columns)} columns and {len(df)} rows...")
    return df

@task
def resume_preprocessing(df):
    def format_row_md(row):
        lines = []
        
        # Header
        request_id = str(row.get('RequestID', '') or '').strip()
        lines.append(f"Resume for {request_id if request_id else 'Unknown'}:")

        
        # Basic Info
        name = str(row.get('Name', '') or '').strip()
        email = str(row.get('Sender Email', '') or '').strip()
        experience = str(row.get('Year of Experience', '') or '').strip()
        lines.append(f"**Name:** {name if name else 'No data available'}  ")
        lines.append(f"**Email:** {email if email else 'No data available'}  ")
        lines.append(f"**Experience:** {experience if experience else 'No data available'}  ")
        
        # Education
        lines.append("**Education**  ")
        edu = str(row.get('Education', '') or '').strip()
        lines.append(f"- {edu}" if edu else "- No data available")
        
        # Skills
        skills_raw = str(row.get('Skills', '') or '').strip()
        lines.append("**Skills**  ")
        if not skills_raw:
            lines.append("- No data available")
        elif any(c in skills_raw for c in [';', ',', '•', '\n']):
            # If it looks like a list, try splitting
            tokens = re.split(r'[;,\n•]', skills_raw)
            skills = [t.strip() for t in tokens if t.strip()]
            if skills:
                for skill in skills:
                    lines.append(f"- {skill}")
            else:
                lines.append("- No data available")
        else:
            # Otherwise, treat as one blob
            lines.append(f"- {skills_raw}")
        
        # Background Summary
        summary = str(row.get('Background Summary', '') or '').strip()
        lines.append("**Background Summary**  ")
        if summary:
            sentences = [s.strip() for s in re.split(r'[.;\n]', summary) if s.strip()]
            if sentences:
                for s in sentences:
                    lines.append(f"- {s}")
            else:
                lines.append("- No data available")
        else:
            lines.append("- No data available")
        
        # Professional History (Simplified to Company and Details)
        hist = str(row.get('Professional History/Working Experiences/Experiences', '') or '').strip()
        lines.append("**Professional History**  ")
        if hist:
            # Regex for detecting company names (simplified)
            company_regex = r'([A-Z][a-zA-Z\s]+(?:Sdn\. Bhd|Inc|Ltd|Corporation)?)'  # Match company names ending with Sdn Bhd or Inc
            
            # Split on occurrences of "Company" or similar delimiters
            segments = re.split(r'(?i)(?=Company|\n)', hist)
            for seg in segments:
                seg = seg.strip()
                if seg:
                    # Extract company name
                    company_match = re.search(company_regex, seg)
                    company_name = company_match.group(0) if company_match else "No company name found"
                    
                    # Normalize "Sdn Bhd" to "Sdn. Bhd."
                    company_name = company_name.replace('Sdn Bhd', 'Sdn. Bhd.')
                    
                    # Clean everything else (Duties and Responsibilities)
                    details = re.sub(r'[^\w\s,;•\n\-\:]', '', seg)  # Remove non-alphanumeric characters except common ones
                    
                    # Add the company name and the remaining details
                    lines.append(f"- Worked in Company: {company_name}")
                    lines.append(f"- Details: {details}")
        else:
            lines.append("- No data available")
        
        # Additional Details (Plain Text, Messy Punctuation)
        lines.append("**Additional Details**  ")
        details_raw = str(row.get('Additional Details', '')).strip()
        
        if not details_raw:
            lines.append("- No data available")
        else:
            # Remove excessive punctuation and split based on common delimiters
            clean_details = re.sub(r'[^\w\s,;•\n\-\:]', '', details_raw)  # Removing non-alphanumeric characters (except common ones)
            parts = re.split(r'[;,•\n]', clean_details)  # Split by common delimiters like semicolons, commas, etc.
            
            # Add the cleaned parts as point-form bullets
            added_any = False
            for part in parts:
                part = part.strip()
                if part:
                    lines.append(f"- {part}")
                    added_any = True
            
            if not added_any:
                lines.append("- No data available")
        
        return "\n".join(lines)
    
    ######################################################################
    # Load data as docs
    ######################################################################

    df['formatted_content'] = df.apply(format_row_md, axis=1)
    
    return df

@task
def embeddings_to_chroma3(df):
    try:
        print("Loading resume data into Chroma...")

        # Load DataFrame into LangChain documents
        loader = DataFrameLoader(df, page_content_column="formatted_content")
        docs = loader.load()
        print(f"Loaded {len(docs)} resume documents...")

        # Initialize embeddings and Chroma store
        embedding = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        vector_store = Chroma(
            collection_name="resumes_collection",
            embedding_function=embedding,
            persist_directory='vector_databases/source',
        )

        # Generate deterministic IDs, texts, and metadata
        ids = [str(uuid.uuid5(uuid.NAMESPACE_DNS, doc.page_content)) for doc in docs]
        texts = [doc.page_content for doc in docs]
        metadatas = [doc.metadata for doc in docs]

        # Compute the sets of IDs
        current_ids = set(ids)
        all_in_store = vector_store._collection.get(ids=None).get("ids", [])
        store_ids = set(all_in_store)

        # Determine which documents to add or delete
        to_add = current_ids - store_ids
        to_delete = store_ids - current_ids

        # Delete stale documents
        if to_delete:
            vector_store._collection.delete(ids=list(to_delete))
            print(f"Deleted {len(to_delete)} outdated resume docs...")

        # Add new documents
        if to_add:
            seen_ids = set()
            new_ids = []
            new_texts = []
            new_metas = []

            for i, t, m in zip(ids, texts, metadatas):
                if i in to_add and i not in seen_ids:
                    seen_ids.add(i)
                    new_ids.append(i)
                    new_texts.append(t)
                    new_metas.append(m)

            vector_store.add_texts(new_texts, metadatas=new_metas, ids=new_ids)
            print(f"Added {len(new_ids)} new resume docs...")
        else:
            print("No new resume documents to add...")

        # Re-fetch updated collection
        updated_docs = vector_store._collection.get(ids=None)
        copied_ids = updated_docs.get("ids", [])
        copied_texts = updated_docs.get("documents", [])
        copied_metas = updated_docs.get("metadatas", [])

        print("Copying resume documents to 'main' collection...")
        # Create or load the 'main' collection
        main_vector_store = Chroma(
            collection_name="main",
            embedding_function=embedding,
            persist_directory='vector_databases/main',
        )

        # Copy data to 'main'
        main_vector_store.add_texts(copied_texts, metadatas=copied_metas, ids=copied_ids)
        print(f"Loaded {len(copied_ids)} documents to 'main' collection...")

    except Exception as e:
        print(f"An error occurred during the resume embedding process: {e}")

@flow
def resume_flow():
    df = resumeloader()
    preprocessed_df = resume_preprocessing(df)
    embeddings_to_chroma3(preprocessed_df)

######################################################################
# Flow 2: Extract from PAIR_JD Request.csv
######################################################################

@task
def jdloader():
    df = pd.read_csv("data/PAIR_JD Request.csv")
    print(f"DataFrame loaded with {len(df.columns)} columns and {len(df)} rows...")
    return df

@task
def jd_preprocessing(df):
    # Combine 'Job Role' and 'Job Description & Requirements'

    # Clean job description by removing extra blank lines
    df['Cleaned Description'] = df['Job Description & Requirements'].astype(str).apply(
        lambda x: re.sub(r'\n\s*\n+', '\n', x.strip())
    )

    # Combine into a single formatted string
    df['Combined'] = (
        'Job Description for ' + df['Job Role'].astype(str).str.strip() + ':\n' +
        df['Cleaned Description']
    )
    
    return df
    
@task 
def embeddings_to_chroma4(df):
    try:
        print("Loading job description data into Chroma...")
        
        # Load DataFrame into LangChain documents
        loader = DataFrameLoader(df, page_content_column="Combined")
        docs = loader.load()

        # Initialize embeddings and Chroma store
        embedding = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        vector_store = Chroma(
            collection_name="jd_collection",
            embedding_function=embedding,
            persist_directory='vector_databases/source',
        )

        # Generate deterministic IDs, texts, and metadata
        ids = [str(uuid.uuid5(uuid.NAMESPACE_DNS, doc.page_content)) for doc in docs]
        texts = [doc.page_content for doc in docs]
        metadatas = [doc.metadata for doc in docs]

        # Compute the sets of IDs
        current_ids = set(ids)
        all_in_store = vector_store._collection.get(ids=None).get("ids", [])
        store_ids = set(all_in_store)

        # Determine which documents to add or delete
        to_add = current_ids - store_ids
        to_delete = store_ids - current_ids

        # Delete stale documents
        if to_delete:
            vector_store._collection.delete(ids=list(to_delete))
            print(f"Deleted {len(to_delete)} outdated JD docs...")

        # Add new documents
        if to_add:
            seen_ids = set()
            new_ids = []
            new_texts = []
            new_metas = []

            for i, t, m in zip(ids, texts, metadatas):
                if i in to_add and i not in seen_ids:
                    seen_ids.add(i)
                    new_ids.append(i)
                    new_texts.append(t)
                    new_metas.append(m)

            vector_store.add_texts(new_texts, metadatas=new_metas, ids=new_ids)
            print(f"Added {len(new_ids)} new JD docs...")
        else:
            print("No new JD documents to add...")


        # Re-fetch updated collection
        updated_docs = vector_store._collection.get(ids=None)
        copied_ids = updated_docs.get("ids", [])
        copied_texts = updated_docs.get("documents", [])
        copied_metas = updated_docs.get("metadatas", [])

        print("Copying jd documents to 'main' collection...")
        # Create or load the 'main' collection
        main_vector_store = Chroma(
            collection_name="main",
            embedding_function=embedding,
            persist_directory='vector_databases/main',
        )

        # Copy data to 'main'
        main_vector_store.add_texts(copied_texts, metadatas=copied_metas, ids=copied_ids)
        print(f"Loaded {len(copied_ids)} documents to 'main' collection...")

    except Exception as e:
        print(f"An error occurred during the jd embedding process: {e}")

@flow
def jd_flow():
    df = jdloader()
    preprocessed_df = jd_preprocessing(df)
    embeddings_to_chroma4(preprocessed_df)

######################################################################
# Flow 3: Extracting text from web page
######################################################################

@task 
def webloader():
    try:
        print("Extracting web page content...")

        urls = [
            "https://www.indeed.com/career-advice/finding-a-job/data-analyst-job-description",
            "https://www.indeed.com/career-advice/finding-a-job/what-is-a-data-scientist",
            "https://sg.indeed.com/career-advice/finding-a-job/data-engineering-job-description",
            "https://www.indeed.com/career-advice/finding-a-job/what-is-a-network-engineer",
            "https://in.indeed.com/career-advice/finding-a-job/what-does-a-software-engineer-do",
            "https://www.indeed.com/career-advice/finding-a-job/consultant",
            "https://uk.indeed.com/career-advice/finding-a-job/what-does-a-project-manager-do",
            "https://sg.indeed.com/career-advice/finding-a-job/what-does-a-solution-architect-do"
        ]

        split_docs = []
        for url in urls:
            print(f"Loading: {url}")
            loader = WebBaseLoader(url)
            docs = loader.load()
            split_docs.extend(docs)

        return split_docs

    except Exception as e:
        print(f"An error occurred while extracting web page data: {e}")

@task
def preprocessing(split_docs):
    try:
        print("Preprocessing web page content...")
        # Remove unnecessary whitespace
        for doc in split_docs:
            doc.page_content = re.sub(r'\s+', ' ', doc.page_content).strip()
            
        return split_docs

    except Exception as e:
        print(f"An error occurred during preprocessing: {e}")

@task
def embeddings_to_chroma2(split_docs):
    try:
        print("Loading web page data into Chroma...")
        # Initialize embeddings 
        embedding = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

        # Initialize Chroma vector store
        vector_store = Chroma(
            collection_name="webpage1_collection",
            embedding_function=embedding,
            persist_directory='vector_databases/source',
        )
        
        # Generate deterministic ID, texts, and metadata
        ids = [str(uuid.uuid5(uuid.NAMESPACE_DNS, doc.page_content)) for doc in split_docs]
        
        # Extract metadata and text content
        texts = [doc.page_content for doc in split_docs]
        metadatas = [doc.metadata for doc in split_docs]

        # Compute the sets of IDs
        current_ids = set(ids)
        all_in_store = vector_store._collection.get(ids=None).get("ids", [])
        store_ids = set(all_in_store)

        # Upsert logic:
        # Existing docs (matching IDs) are not modified, persists in vector store
        # Stale docs (IDs in store but not in DF) are deleted
        # New docs (IDs in DF but not in store) are added to vector store
        to_add = current_ids - store_ids      # IDs in DF but not in store
        to_delete = store_ids - current_ids   # IDs in store but not in DF

        # Delete stale documents
        if to_delete:
            vector_store._collection.delete(ids=list(to_delete))
            print(f"Deleted {len(to_delete)} outdated webpage docs...")

        # Add new documents
        if to_add:
            seen_ids = set()
            new_ids = []
            new_texts = []
            new_metas = []

            for i, t, m in zip(ids, texts, metadatas):
                if i in to_add and i not in seen_ids:
                    seen_ids.add(i)
                    new_ids.append(i)
                    new_texts.append(t)
                    new_metas.append(m)

            vector_store.add_texts(new_texts, metadatas=new_metas, ids=new_ids)
            print(f"Added {len(new_ids)} new webpage docs...")
        else:
            print("No new webpage documents to add...")
            

        print("Copying documents to 'main' collection...")
        # Re-fetch updated collection
        updated_docs = vector_store._collection.get(ids=None)
        copied_ids = updated_docs.get("ids", [])
        copied_texts = updated_docs.get("documents", [])
        copied_metas = updated_docs.get("metadatas", [])

        # Create or load the 'main' collection
        main_vector_store = Chroma(
            collection_name="main",
            embedding_function=embedding,
            persist_directory='vector_databases/main',
        )

        # Copy data to 'main'
        main_vector_store.add_texts(copied_texts, metadatas=copied_metas, ids=copied_ids)
        print(f"Loaded {len(copied_ids)} documents to 'main' collection...")
        
    except Exception as e:
        print(f"An error occurred during the embedding web page data process: {e}")

@flow
def web_page_flow():
    split_docs = webloader()
    preprocessed_docs = preprocessing(split_docs)
    embeddings_to_chroma2(preprocessed_docs)

######################################################################
# Flow 4: Extracting text from PDFs
######################################################################

@task 
def pdfloader():
    try:
        print("Extracting PDF content...")
        file_path = "./data/job-description-compendium-by-workable.pdf"
        loader = PyPDFLoader(file_path, mode="page")
        all_pages = loader.load()
        docs = all_pages[13:185]
    
        return docs

    except Exception as e:
        print(f"An error occurred while extracting PDF data: {e}")

@task
def pdf_preprocessing(docs):
    try:
        # Filter out documents with less than 100 characters
        filtered_docs = [doc for doc in docs if len(doc.page_content.strip().split()) >= 80] 
        print(f"Total docs after filtering: {len(filtered_docs)}")
            
        return filtered_docs

    except Exception as e:
        print(f"An error occurred during preprocessing: {e}")
        
@task
def embeddings_to_chroma5(docs):
    try:
        print("Loading PDF data into Chroma...")
        # Initialize embeddings 
        embedding = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

        # Initialize Chroma vector store
        vector_store = Chroma(
            collection_name="pdf_collection",
            embedding_function=embedding,
            persist_directory='vector_databases/source',
        )
        
        # Generate deterministic ID, texts, and metadata
        ids = [str(uuid.uuid5(uuid.NAMESPACE_DNS, doc.page_content)) for doc in docs]
        
        # Extract metadata and text content
        texts = [doc.page_content for doc in docs]
        metadatas = [doc.metadata for doc in docs]

        # Compute the sets of IDs
        current_ids = set(ids)
        all_in_store = vector_store._collection.get(ids=None).get("ids", [])
        store_ids = set(all_in_store)

        # Upsert logic:
        # Existing docs (matching IDs) are not modified, persists in vector store
        # Stale docs (IDs in store but not in DF) are deleted
        # New docs (IDs in DF but not in store) are added to vector store
        to_add = current_ids - store_ids      # IDs in DF but not in store
        to_delete = store_ids - current_ids   # IDs in store but not in DF

        # Delete stale documents
        if to_delete:
            vector_store._collection.delete(ids=list(to_delete))
            print(f"Deleted {len(to_delete)} outdated PDF docs...")

        # Add new documents
        if to_add:
            seen_ids = set()
            new_ids = []
            new_texts = []
            new_metas = []

            for i, t, m in zip(ids, texts, metadatas):
                if i in to_add and i not in seen_ids:
                    seen_ids.add(i)
                    new_ids.append(i)
                    new_texts.append(t)
                    new_metas.append(m)

            vector_store.add_texts(new_texts, metadatas=new_metas, ids=new_ids)
            print(f"Added {len(new_ids)} new PDF docs...")
        else:
            print("No new PDF documents to add...")
        
        
        print("Copying documents to 'main' collection...")
        # Re-fetch updated collection
        updated_docs = vector_store._collection.get(ids=None)
        copied_ids = updated_docs.get("ids", [])
        copied_texts = updated_docs.get("documents", [])
        copied_metas = updated_docs.get("metadatas", [])

        # Create or load the 'main' collection
        main_vector_store = Chroma(
            collection_name="main",
            embedding_function=embedding,
            persist_directory='vector_databases/main',
        )

        # Copy data to 'main'
        main_vector_store.add_texts(copied_texts, metadatas=copied_metas, ids=copied_ids)
        print(f"Loaded {len(copied_ids)} documents to 'main' collection...")
            
    except Exception as e:
        print(f"An error occurred during the embedding PDF data process: {e}")
    
    # Place this at the last task of the last flow
    main_docs = main_vector_store._collection.get(ids=None)
    num_documents = len(main_docs.get("ids", []))
    print(f"The 'main' collection contains {num_documents} documents...")

@flow
def pdf_flow():
    docs = pdfloader()
    filtered_docs = pdf_preprocessing(docs)
    embeddings_to_chroma5(filtered_docs)
    
######################################################################
# Main flow 
######################################################################
       
@flow
def main():
    # Define the directory path
    dir_path = 'vector_databases/main'

    # Check if the directory exists
    if os.path.exists(dir_path) and os.path.isdir(dir_path):
        # Delete the directory and all of its contents
        shutil.rmtree(dir_path)
        print(f"Main directory has been deleted...")
    else:
        print("Main Directory does not exist, proceeding...")

    resume_flow()
    jd_flow()
    web_page_flow()
    pdf_flow()
    
    print("All flows have been executed...")


# Run the flow
if __name__ == "__main__":
    main.serve(name="fyp-deployment", interval=90)