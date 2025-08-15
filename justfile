set shell := ["powershell.exe"]

alias r := run

alias c := clean

run:
    python main.py

clean:
    rm -rf results

# test:
#     pytest -v
