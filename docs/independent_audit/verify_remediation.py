"""Reproduce release interface, wheel, replay and manuscript checks from the root."""
from pathlib import Path
import argparse,json,os,shutil,subprocess,sys,tempfile
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))


def interfaces():
    import nbformat
    from nbclient import NotebookClient
    from jupyter_client import KernelManager
    from streamlit.testing.v1 import AppTest
    p=ROOT/'notebooks/07_exact_latent_flow_matching.ipynb';nb=nbformat.read(p,as_version=4)
    km=KernelManager(kernel_name='python3')
    km.kernel_spec.argv=[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}']
    NotebookClient(nb,timeout=180,resources={'metadata':{'path':str(ROOT)}},km=km).execute()
    nbformat.write(nb,p)
    print('Notebook executed:',sum(c.cell_type=='code' for c in nb.cells),'code cells')
    app=AppTest.from_file(str(ROOT/'app.py'),default_timeout=90).run()
    assert not app.exception,[str(e.value) for e in app.exception]
    pages=app.radio(key='demo_page').options
    for page in pages:
        app.radio(key='demo_page').set_value(page).run()
        assert not app.exception,[str(e.value) for e in app.exception]
    print('Streamlit AppTest: no exceptions; demonstration pages',len(pages))


def wheel():
    area=ROOT/'.verification';area.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=area) as directory:
        d=Path(directory)
        subprocess.run([sys.executable,'-m','pip','wheel',str(ROOT),'--no-deps','--no-build-isolation','-w',str(d)],check=True)
        whl=next(d.glob('*.whl'));site=d/'site'
        subprocess.run([sys.executable,'-m','pip','install','--no-deps','--target',str(site),str(whl)],check=True)
        env=os.environ.copy();env['PYTHONPATH']=str(site)
        for func in ['evaluate_main','risk_main']:
            code=f"import arbfreeivs; print('IMPORTED:',arbfreeivs.__file__); from arbfreeivs.cli import {func}; {func}(['--help'])"
            subprocess.run([sys.executable,'-c',code],cwd=d,env=env,check=True)
    print('Wheel imports and both CLI functions verified outside source checkout')


def replay():
    from niftyvol.risk import score_archive
    area=ROOT/'.verification';area.mkdir(exist_ok=True)
    for name in ['memoryless_seed0','history_seed0']:
        run=ROOT/'results/verified'/name
        with tempfile.TemporaryDirectory(dir=area) as directory:
            output=Path(directory)/'replay'
            subprocess.run([sys.executable,str(ROOT/'scripts/run_risk_v2.py'),'evaluate','--root',str(ROOT),
                            '--checkpoint',str(run/'checkpoint.pt'),'--out',str(output),'--max-days','8'],cwd=ROOT,check=True)
            with np.load(output/'forecasts.npz') as actual,np.load(run/'forecasts.npz') as original:
                np.testing.assert_allclose(actual['VE'],original['VE'][:8],rtol=0,atol=0)
                np.testing.assert_array_equal(actual['REAL'],original['REAL'][:8])
            recalculated=score_archive(run/'forecasts.npz');saved=json.loads((run/'risk_results.json').read_text())
            assert recalculated['books']==saved['books']
            print(name,': saved-bundle replay identical; all book/level statistics match forecasts')
        # Existing output directories must fail before loading or writing data.
        rejected=subprocess.run([sys.executable,str(ROOT/'scripts/run_risk_v2.py'),'evaluate','--checkpoint',str(run/'checkpoint.pt'),
                                 '--out',str(run)],cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
        assert rejected.returncode!=0 and 'Output already exists' in rejected.stdout
    print('Both pipelines reject accidental output overwrites')


def paper():
    folder=ROOT/'paper/research_paper';exe=shutil.which('pdflatex')
    if exe is None:exe=str(ROOT.parent/'viraj/TinyTeX/bin/windows/pdflatex.exe')
    for n in (1,2):
        result=subprocess.run([exe,'-interaction=nonstopmode','-halt-on-error','main.tex'],cwd=folder,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace')
        (ROOT/f'docs/independent_audit/evidence/remediation_latex_pass{n}.txt').write_text(result.stdout,encoding='utf-8')
        print('LaTeX pass',n,'exit',result.returncode);print('\n'.join(result.stdout.splitlines()[-3:]));result.check_returncode()
    import pymupdf
    from PIL import Image,ImageDraw
    out=ROOT/'.verification/paper_review';out.mkdir(parents=True,exist_ok=True)
    doc=pymupdf.open(folder/'main.pdf');tiles=[]
    for i,page in enumerate(doc):
        png=out/f'page_{i+1:02d}.png';page.get_pixmap(matrix=pymupdf.Matrix(1.1,1.1)).save(png)
        im=Image.open(png).convert('RGB');im.thumbnail((300,430));tile=Image.new('RGB',(320,460),'#ddd');tile.paste(im,((320-im.width)//2,20));ImageDraw.Draw(tile).text((8,440),str(i+1),fill='black');tiles.append(tile)
    contact=Image.new('RGB',(1600,460*((len(tiles)+4)//5)),'white')
    for i,im in enumerate(tiles):contact.paste(im,((i%5)*320,(i//5)*460))
    contact.save(out/'contact.png');print('Rendered',len(doc),'pages for visual inspection')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('check',choices=['interfaces','wheel','replay','paper']);a=p.parse_args()
    globals()[a.check]()
