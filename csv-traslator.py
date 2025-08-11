# NOTE ON COSTS (rough guidance; check current pricing on OpenAI's site):
#Every about 1000 characters is about 0.06$ with chat gpt 4

import os
import pandas as pd
from openai import OpenAI

# ========= USER PARAMETERS (EDIT THESE) =========
# Path to the CSV file you want to translate (absolute or relative)
source_csv_path = "<PATH TO THE CSV TO TRANSLATE>"

# Exact name of the column in the CSV that should be translated (e.g., '.it-IT')
column_to_translate = "<EXACT COLUMN HEADER TO TRANSLATE>"

# Short domain context to help the model translate properly
# (e.g., "industrial manufacturing, tube processing, tube machining")
translation_context = "<SHORT DOMAIN CONTEXT>"

# Output folder where the translated CSV will be saved (will be created if it doesn't exist)
output_folder = "<OUTPUT FOLDER PATH>"

# Output filename for the resulting CSV (e.g., 'translated.csv')
output_filename = "<OUTPUT CSV FILENAME>"

# Language names to inform the prompt (e.g., "Italian", "Estonian")
input_language = "<SOURCE LANGUAGE NAME>"
output_language = "<TARGET LANGUAGE NAME>"

# CSV reading details (change only if needed)
csv_encoding = "latin1"   # Change if your CSV uses a different encoding (e.g., 'utf-8')
csv_separator = ";"       # Change if your CSV uses a different delimiter (e.g., ',')

# OpenAI model to use
model_name = "gpt-4o"     # You can switch to another model if desired

# Initialize OpenAI client (set your key as an environment variable: OPENAI_API_KEY)
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
# ===============================================


def translate_with_gpt(text: str, context: str, src_lang: str, tgt_lang: str) -> str:
    """
    Translate a single string using the OpenAI Chat Completions API.
    """
    prompt = (
        f"Translate the following sentence from {src_lang} to {tgt_lang}.\n"
        f"Context: {context}\n"
        f"Sentence: {text}"
    )

    try:
        response = client.chat.completions.create(
            model=model_name,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        print(f"Translation error: {e}")
        # Fall back to the original text if translation fails
        return text


def translate_csv_column(
    csv_path: str,
    column: str,
    context: str,
    output_csv_path: str,
    src_lang: str,
    tgt_lang: str,
    encoding: str = "latin1",
    separator: str = ";"
) -> pd.DataFrame:
    """
    Load a CSV, translate a specific column, and save a two-column CSV
    (original + translated) to the chosen output path.
    """
    df = pd.read_csv(csv_path, encoding=encoding, sep=separator)
    if column not in df.columns:
        raise ValueError(f"The column '{column}' does not exist in the file.")

    total_rows = len(df)
    originals_char_count = 0
    translated_char_count = 0
    results = []

    for i, text in enumerate(df[column]):
        if pd.isna(text):
            results.append("")
            continue

        text_str = str(text)
        originals_char_count += len(text_str)

        translated = translate_with_gpt(
            text_str, context=context, src_lang=src_lang, tgt_lang=tgt_lang
        )
        translated_char_count += len(str(translated))
        results.append(translated)

        print(f"[{i+1}/{total_rows}] {text_str} → {translated}")

    new_col = f"{tgt_lang}_Translation"
    df[new_col] = results

    # Ensure output directory exists and write a compact two-column CSV
    os.makedirs(os.path.dirname(output_csv_path), exist_ok=True)
    df[[column, new_col]].to_csv(output_csv_path, index=False)

    print(f"\nTranslation complete. File saved to: {output_csv_path}")
    print(f"Original characters: {originals_char_count}")
    print(f"Translated characters: {translated_char_count}")

    return df[[column, new_col]]


# ========= FINAL EXECUTION =========
output_csv_path = os.path.join(output_folder, output_filename)

result_df = translate_csv_column(
    csv_path=source_csv_path,
    column=column_to_translate,
    context=translation_context,
    output_csv_path=output_csv_path,
    src_lang=input_language,
    tgt_lang=output_language,
    encoding=csv_encoding,
    separator=csv_separator
)
