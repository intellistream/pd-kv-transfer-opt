"""Apply after stopping failed native check, before new service startup."""
from pathlib import Path
from shutil import copyfile
import sys
code=Path('code')
copyfile(Path(sys.argv[1])/'code/start_node.py',code/'start_node.py')
(code/'SELF').touch()
p=code/'dual_load.py'
s=p.read_text()
assert s.count('if own not in here and os.path.exists')==1
p.write_text(s.replace('if own not in here and os.path.exists','if "-check-" not in rid and own not in here and os.path.exists'))
