MATERIALAI - UPDATED STREAMLIT DASHBOARD

1. Keep this folder structure:
   Carbon footprint ai agent/
   |-- app.py
   |-- data/
   |   `-- steel_data.xlsx
   `-- src/
       |-- vision_analyzer.py
       |-- vision_ui.py
       |-- analysis.py
       |-- benchmark_analysis.py
       |-- calculator.py
       |-- data_loader.py
       `-- material_analyzer.py

2. Open PowerShell in this project folder.

3. Activate your existing virtual environment if you use one:
   .venv\Scripts\Activate.ps1

4. Install dependencies if needed:
   py -m pip install streamlit openpyxl pillow

5. Start the dashboard:
   py -m streamlit run app.py

NOTES
- The dashboard uses OpenPyXL and the Python standard library. It does not use Pandas.
- Keep data/steel_data.xlsx in the data folder.
- AI Vision continues to use the existing src/vision_ui.py and src/vision_analyzer.py.
- Ollama must be running locally for local vision analysis. The selected Ollama model must already be downloaded.
- The HTML report is a database summary, not a product-specific life-cycle assessment.
- General-industry benchmarks are intentionally labelled separately from grade-specific data.
