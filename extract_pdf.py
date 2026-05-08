import pypdf
with open('pdf_text.txt', 'w', encoding='utf-8') as f:
    reader = pypdf.PdfReader('sn-article (14).pdf')
    f.write(''.join([page.extract_text() for page in reader.pages[:5]]))
