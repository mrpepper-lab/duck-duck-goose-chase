# Duck, Duck, Goose Chase

INFO-H517 Visualization Design — Martin Pepper

This standalone application uses the same Python source and embedded CSS as the final notebook. The dataset loads from the published Google Sheets CSV. Saved investigations are browser-local and three example investigations are generated on first visit.

## Local development

```sh
pip install -r requirements.txt
python app.py
```

## Render deployment

1. Create a GitHub repository and upload `app.py`, `requirements.txt`, and this README at its root.
2. Create a Render Web Service, connect the repository, and choose the Python runtime and Free instance.
3. Set build command to `pip install -r requirements.txt`.
4. Set start command to `gunicorn app:server --bind 0.0.0.0:$PORT`.
5. Deploy and open the resulting URL in a separate browser session. Test the three charts, window refinement, annotations, save/reopen and ZIP export.
6. Add the public URL and Microsoft Stream walkthrough link to the submitted Colab notebook.

Free hosting can sleep when idle. Browser-local data does not transfer automatically between Colab and Render origins. No database or credentials are required. The CSS is embedded in `app.py` to keep the Colab and Render implementations identical.

## Validation status

Python syntax, notebook structure, Plotly figure serialization, selection/state transitions, example creation and two-CSV ZIP export were tested locally using measurements reconstructed from the original notebook chart outputs. Dash package installation and live browser interaction were unavailable in that environment. Verify live callbacks, chart resizing, storage hydration and layout in Colab before deployment.
