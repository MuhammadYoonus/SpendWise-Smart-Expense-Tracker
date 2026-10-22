import sys
from pathlib import Path
import runpy
root=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(root))
import database
database.DB_PATH=Path(__file__).parent / 'expenses.db'
runpy.run_path(str(root/'app.py'),run_name='__main__')
