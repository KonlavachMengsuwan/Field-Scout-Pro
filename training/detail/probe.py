"""Lightweight validation runner, building only the selected branch with its production functions."""
from pathlib import Path
import base64,json,sys
D=Path(__file__).resolve().parent
W=D.parent
web=W/'pro/web/package/dist'
if not web.is_dir():raise FileNotFoundError('Restore ONNX Runtime Web from the local v1.0 Training kit.')
def txt(p):return p.read_text('utf-8-sig')
def main(p):
    assert p in ('potato','tiny')
    s=txt(W/'multi/browser.js')
    s=s[:s.index('  async function autoField')]
    s=s.replace('__PRO_CFG__','{}').replace('__CLASSES__',txt(W/'species/classes.json')).replace('__CROPS__',txt(W/'cropid/classes.json'))
    ids={p+'-model':D/'trained'/(p+'.onnx'),'ort-wasm':web/'ort-wasm-simd.wasm'}
    if p=='potato':ids['species-model']=W/'cropid/identity.onnx'
    s=s[:s.index('      for(const id of [')]+'      for(const id of '+json.dumps([k[:-6] for k in ids if k.endswith('-model')])+'){\n'+s[s.index('        models[id]'):]
    s+=txt(D/'tiles.js')+"""\n window.runProbe=async function(pic,kind){init??=load();return detailViews(await init,pic,()=>{},kind)};})();"""
    html='<!doctype html><meta charset="utf-8"><title>Local model validation</title>'
    for k,f in ids.items():html+='<script type="application/octet-stream" id="'+k+'">'+base64.b64encode(f.read_bytes()).decode()+'</script>\n'
    for code in [txt(web/'ort.wasm.min.js').split('//# sourceMappingURL=')[0],txt(W/'overlap/overlap.js'),txt(W/'multi/core.js'),s]:
        html+='<script>'+code+'\n</script>\n'
    (D/(p+'.html')).write_text(html,encoding='utf8')
if __name__=='__main__':main(sys.argv[1])
