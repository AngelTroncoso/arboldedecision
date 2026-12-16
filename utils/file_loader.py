"""
utils/file_loader.py
Handles loading uploaded files into pandas DataFrames.
"""

import pandas as pd
import io


def load_file(uploaded_file):
    """
    Load an uploaded Streamlit file into a pandas DataFrame.

    Parameters
    ----------
    uploaded_file : UploadedFile
        File object from st.file_uploader.

    Returns
    -------
    tuple[pd.DataFrame | None, str | None]
        (dataframe, error_message). If loading succeeds error_message is None.
        If loading fails dataframe is None and error_message describes the problem.
    """
    if uploaded_file is None:
        return None, "No se proporcionó ningún archivo."

    filename = uploaded_file.name.lower()

    try:
        if filename.endswith(".csv"):
            df = pd.read_csv(uploaded_file)
            return df, None

        elif filename.endswith(".xlsx") or filename.endswith(".xls"):
            df = pd.read_excel(uploaded_file)
            return df, None

        elif filename.endswith(".txt"):
            content = uploaded_file.read().decode("utf-8", errors="replace")
            uploaded_file.seek(0)
            # Try comma, tab then space separator in order
            for sep in [",", "\t", " "]:
                try:
                    df = pd.read_csv(io.StringIO(content), sep=sep)
                    if df.shape[1] > 1:
                        return df, None
                except Exception:
                    continue
            # Fallback: single-column read
            df = pd.read_csv(io.StringIO(content))
            return df, None

        elif filename.endswith(".pdf"):
            try:
                import pdfplumber
            except ImportError:
                return None, "pdfplumber no está instalado. Ejecute: pip install pdfplumber"

            tables = []
            with pdfplumber.open(uploaded_file) as pdf:
                for page in pdf.pages:
                    page_tables = page.extract_tables()
                    for table in page_tables:
                        if table and len(table) > 1:
                            headers = table[0]
                            rows = table[1:]
                            tables.append(pd.DataFrame(rows, columns=headers))

            if not tables:
                return None, (
                    "El PDF no contiene tablas estructuradas. "
                    "Se recomienda usar formato CSV o Excel."
                )

            df = pd.concat(tables, ignore_index=True)
            # Clean up: convert numeric-looking columns
            for col in df.columns:
                try:
                    df[col] = pd.to_numeric(df[col])
                except (ValueError, TypeError):
                    pass
            return df, None

        else:
            return None, f"Formato de archivo no soportado: {filename}"

    except Exception as exc:
        return None, f"Error al cargar el archivo: {str(exc)}"
