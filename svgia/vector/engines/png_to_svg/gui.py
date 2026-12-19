"""Optional local PNG-to-SVG preview and line adjustment interface."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import subprocess
import tempfile

from PIL import Image
from .converter import Settings, convert, load_potrace


def preview_settings(thickness, rounding, threshold, compact):
    return Settings(engine='potrace', background='white', thickness=thickness,
                    rounding=rounding, threshold=threshold,
                    precision=0 if compact else 2,
                    grid_scale=4 if compact and not (thickness or rounding) else 1,
                    tolerance=.5 if compact else .2, compound=compact,
                    despeckle=1 if compact else 0)


def make_preview(source, settings):
    """Run the real converter and render the exact SVG that will be saved."""
    svg,report=convert(source,settings)
    exe=shutil.which('inkscape')
    if not exe:raise ValueError('Instale o Inkscape para visualizar o SVG.')
    with tempfile.TemporaryDirectory(prefix='svgia-preview-') as temp:
        src=Path(temp)/'preview.svg';dst=Path(temp)/'preview.png'
        src.write_text(svg,encoding='utf-8')
        w,h=report['source_width'],report['source_height']
        size_arg='--export-width=440' if w>=h else '--export-height=440'
        proc=subprocess.run([exe,str(src),size_arg,f'--export-filename={dst}'],
                            capture_output=True,timeout=60)
        if proc.returncode or not dst.exists():raise ValueError('Inkscape não renderizou a prévia.')
        with Image.open(dst) as im:preview=im.convert('RGBA')
    return svg,report,preview


def main():
    try:
        import tkinter as tk
        from tkinter import ttk, filedialog, messagebox
        from PIL import ImageTk
    except ImportError as e:
        raise SystemExit('Interface opcional: sudo apt install python3-tk; python -m pip install Pillow') from e
    if not load_potrace():raise SystemExit('Instale libpotrace0 para gerar curvas suaves.')
    if not shutil.which('inkscape'):raise SystemExit('Instale inkscape para a prévia.')
    try:root=tk.Tk()
    except tk.TclError as e:raise SystemExit('Abra a interface em uma sessão gráfica local.') from e
    root.title('SVGIA · PNG para SVG')
    root.minsize(640,550)
    window=ttk.Frame(root,padding=12);window.pack(fill='both',expand=True)
    controls=ttk.Frame(window);controls.pack(fill='x')
    images=ttk.Frame(window);images.pack(fill='both',expand=True,pady=(12,8))
    images.columnconfigure(0,weight=1,uniform='preview')
    images.columnconfigure(1,weight=1,uniform='preview')
    images.rowconfigure(1,weight=1)
    ttk.Label(images,text='PNG original').grid(row=0,column=0)
    ttk.Label(images,text='SVG convertido').grid(row=0,column=1)
    original=ttk.Label(images,anchor='center');original.grid(row=1,column=0,sticky='nsew')
    rendered=ttk.Label(images,anchor='center');rendered.grid(row=1,column=1,sticky='nsew')
    status=tk.StringVar(value='Abra um PNG para começar.')
    ttk.Label(window,textvariable=status,wraplength=620).pack(fill='x')
    filename=tk.StringVar(value='Nenhum arquivo aberto')
    thickness=tk.DoubleVar(value=0);rounding=tk.DoubleVar(value=0)
    threshold=tk.StringVar(value='auto');compact=tk.BooleanVar(value=True)
    state={'source':None,'svg':None,'key':None,'future':None}
    pool=ThreadPoolExecutor(max_workers=1)

    def key():
        return (state['source'],thickness.get(),rounding.get(),threshold.get().strip(),compact.get())

    def changed(*_):
        state['svg']=None;save.configure(state='disabled')
        if state['source'] and state['future'] is None:
            status.set('Parâmetros alterados. Atualize a prévia.')

    def show(label,im):
        im.thumbnail((440,440),Image.Resampling.LANCZOS)
        label.photo=ImageTk.PhotoImage(im);label.configure(image=label.photo)

    def open_file():
        path=filedialog.askopenfilename(filetypes=[('PNG','*.png *.PNG')])
        if not path:return
        try:
            with Image.open(path) as im:
                if im.format!='PNG' or im.width*im.height>16_000_000:raise ValueError('PNG inválido ou muito grande.')
                show(original,im.convert('RGBA'))
        except (OSError,ValueError) as e:
            messagebox.showerror('PNG inválido',str(e));return
        state['source']=Path(path);filename.set(Path(path).name)
        rendered.configure(image='');changed();refresh()

    def poll():
        future=state['future']
        if future is None:return
        if not future.done():root.after(75,poll);return
        state['future']=None;update.configure(state='normal')
        try:svg,report,im=future.result()
        except Exception as e:
            status.set(f'Erro: {e}');return
        if state['key']!=key():
            status.set('Parâmetros alterados. Atualize a prévia.');return
        show(rendered,im);state['svg']=svg;save.configure(state='normal')
        status.set(f"{report['paths']} paths · {report['svg_bytes']:,} bytes · {report['vec2_tokens_local']:,} tokens VEC2 locais")

    def refresh():
        if state['source'] is None or state['future'] is not None:return
        try:
            raw=threshold.get().strip()
            settings=preview_settings(thickness.get(),rounding.get(),'auto' if raw=='auto' else int(raw),compact.get())
        except ValueError as e:status.set(f'Parâmetros inválidos: {e}');return
        changed();state['key']=key()
        update.configure(state='disabled');status.set('Gerando SVG e prévia…')
        state['future']=pool.submit(make_preview,state['source'],settings)
        root.after(75,poll)

    def save_file():
        if state['svg'] is None or state['key']!=key():return
        dst=filedialog.asksaveasfilename(defaultextension='.svg',initialfile=state['source'].stem+'.svg',
                                         filetypes=[('SVG','*.svg')])
        if not dst:return
        try:Path(dst).write_text(state['svg']+'\n',encoding='utf-8')
        except OSError as e:messagebox.showerror('Erro ao salvar',str(e));return
        status.set(f'Salvo: {dst}')

    ttk.Button(controls,text='Abrir PNG',command=open_file).grid(row=0,column=0,sticky='w')
    ttk.Label(controls,textvariable=filename).grid(row=0,column=1,columnspan=3,sticky='w',padx=8)
    ttk.Label(controls,text='Espessura (Δ px)').grid(row=1,column=0,sticky='w')
    tk.Scale(controls,from_=-8,to=8,resolution=.5,orient='horizontal',variable=thickness,showvalue=True).grid(row=1,column=1,sticky='ew')
    ttk.Label(controls,text='Suavização (px)').grid(row=2,column=0,sticky='w')
    tk.Scale(controls,from_=0,to=4,resolution=.25,orient='horizontal',variable=rounding,showvalue=True).grid(row=2,column=1,sticky='ew')
    ttk.Label(controls,text='Limiar (auto ou 0–255)').grid(row=3,column=0,sticky='w')
    ttk.Entry(controls,textvariable=threshold,width=10).grid(row=3,column=1,sticky='w')
    ttk.Checkbutton(controls,text='SVG compacto para VEC2',variable=compact).grid(row=1,column=2,sticky='w',padx=12)
    update=ttk.Button(controls,text='Atualizar prévia',command=refresh);update.grid(row=2,column=2,sticky='ew',padx=12)
    save=ttk.Button(controls,text='Salvar SVG',command=save_file,state='disabled');save.grid(row=3,column=2,sticky='ew',padx=12)
    controls.columnconfigure(1,weight=1)
    for var in (thickness,rounding,threshold,compact):var.trace_add('write',changed)
    def close():
        pool.shutdown(wait=False,cancel_futures=True);root.destroy()
    root.protocol('WM_DELETE_WINDOW',close)
    root.mainloop()


if __name__=='__main__':main()
