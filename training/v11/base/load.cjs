// Load a fresh, writable copy before every replay. Detail.apply mutates field.masks.
'use strict';
const fs=require('node:fs'),path=require('node:path'),zlib=require('node:zlib'),assert=require('node:assert/strict');
assert.equal(require('node:os').endianness(),'LE','The masks were captured in a little-endian Chrome build');
function file(name) {
  assert(/^[a-zA-Z0-9_-]+\.jpg$/.test(name));
  return path.join(__dirname,'cache',name+'.gz');
}
function load(name,source=file(name)) {
  const {field,raw}=JSON.parse(zlib.gunzipSync(fs.readFileSync(source)));
  const u16=Buffer.from(field.masks,'base64');
  field.masks=new Uint16Array(u16.buffer,u16.byteOffset,u16.byteLength/2);
  assert.equal(field.masks.length,raw.w*raw.h);
  for(const p of raw.detail.tiny.concat(raw.detail.potatoes)){
    const b=Buffer.from(p.values,'base64');
    p.values=new Int8Array(b.buffer,b.byteOffset,b.byteLength);
    assert.equal(p.values.length,(p.x2-p.x1)*(p.y2-p.y1));
  }
  return {field,raw};
}
module.exports={load,file};
