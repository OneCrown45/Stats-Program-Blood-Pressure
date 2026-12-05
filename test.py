import contextlib
import hashlib
import io
 
buffer = io.StringIO()
 
with contextlib.redirect_stdout(buffer):
    import main
 
output = buffer.getvalue()
output = output.split("\n\n")
headers = [output[i] for i in (0,2,4)]
answers = [output[i] for i in (1,3,5)]

with open('checksums', 'r') as f:
    checksums = f.read().split("\n")

for h, a, c in zip(headers, answers, checksums):
    print(f"{h:<35} {c == hashlib.sha256(a.encode("utf-8")).hexdigest()}")
