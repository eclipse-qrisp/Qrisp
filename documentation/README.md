# Documentation for qrisp project
This README gives an overview of the relevant files of the documentation page development.\
The documentation is build with sphinx. For further information I recommend the following tutorial:\
[How to Document using Sphinx: Part 1—Setting up](https://www.youtube.com/watch?v=WcUhGT4rs5o)

# Running the documentation server for preview
Using sphinx-autobuild package, you can run a local server to preview the documentation page.

To run the live server, navigate to the documentation folder and use the following command:
```bash
    sphinx-autobuild source build/html --open-browser
```

# Setup page    
Every page of the documentation website is designed in the related .rst file inside the source folder.\
Each page needs to be integrated via index.rst file.\
Of further interest is the conf.py, check out the recommended tutorial for its functionality.

# Creating the actual html page
Run these commands from the documentation folder, inside your virtual environment.

## Linux
```bash
    make docs-install
    make html
```
The `make docs-install` command installs the Python documentation requirements
and the `pandoc` system package. The `make html` command generates the html
pages inside the build/html folder.

## Windows
Install pandoc once:
```powershell
    winget install --id JohnMacFarlane.Pandoc
```
Open a new terminal so `pandoc` is on your `PATH`. Then
reactivate the virtual environment, install the requirements, and build the docs with the ``make.bat`` script:
```powershell
    pip install -e "..[docs,xdsl]"
    pip install --no-deps -r requirements-cudaq.txt
    .\make.bat html
```
The html pages are generated inside the build\html folder.

Opening the index.html file in the browser displays the build version of the documentation page.