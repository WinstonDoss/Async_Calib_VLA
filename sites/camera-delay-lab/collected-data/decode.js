// The published episodes are NumPy arrays in ZIP archives. Read the central
// directory so ZIP64 local headers from NumPy are supported.
async function loadArrays(buffer) {
  const view = new DataView(buffer), bytes = new Uint8Array(buffer), text = new TextDecoder();
  let end = buffer.byteLength - 22;
  while (end >= 0 && view.getUint32(end,true) !== 0x06054b50) end--;
  if (end < 0) throw Error('Invalid episode archive');
  let p = view.getUint32(end+16,true);
  const wanted = new Set(['image','age','state','success']), arrays = {};
  for (let i=0;i<view.getUint16(end+10,true);i++) {
    if (view.getUint32(p,true)!==0x02014b50) throw Error('Invalid ZIP directory');
    const nameLen=view.getUint16(p+28,true), local=view.getUint32(p+42,true);
    const name=text.decode(bytes.subarray(p+46,p+46+nameLen)).replace(/\.npy$/,'');
    if (wanted.has(name)) {
      const begin=local+30+view.getUint16(local+26,true)+view.getUint16(local+28,true);
      const packed=bytes.subarray(begin,begin+view.getUint32(p+20,true));
      const method=view.getUint16(p+10,true);
      if (method!==0 && method!==8) throw Error('Unsupported ZIP compression');
      const raw=method===0 ? packed.slice().buffer : await new Response(new Blob([packed]).stream().pipeThrough(new DecompressionStream('deflate-raw'))).arrayBuffer();
      const header=new DataView(raw), major=header.getUint8(6);
      const offset=major===1?10:12, length=major===1?header.getUint16(8,true):header.getUint32(8,true);
      const desc=text.decode(new Uint8Array(raw,offset,length));
      const type=desc.match(/'descr':\s*'([^']+)'/)?.[1];
      const types={'|u1':Uint8Array,'|b1':Uint8Array,'<i2':Int16Array,'<f4':Float32Array};
      if (!types[type] || !desc.includes('False')) throw Error('Unexpected episode array format');
      arrays[name]=new types[type](raw,offset+length);
    }
    p+=46+nameLen+view.getUint16(p+30,true)+view.getUint16(p+32,true);
  }
  return arrays;
}
self.onmessage=async ({data:{id,url}})=>{
  try {
    const response=await fetch(url,{credentials:'omit'});
    if (!response.ok) throw Error('Dataset server returned '+response.status);
    const {image,age,state,success}=await loadArrays(await response.arrayBuffer());
    const n=age.length, size=128*128*3;
    if (!n || image.length!==size*n || state.length!==4*n || success.length!==1) throw Error('Unexpected episode dimensions');
    // Store each consecutive identical image once, including stationary periods.
    const index=new Uint16Array(n), unique=[];
    for (let i=0;i<n;i++) {
      const frame=image.subarray(i*size,(i+1)*size), prev=unique.at(-1);
      let different=!prev;
      if (prev) for (let j=0;j<size;j++) if(frame[j]!==prev[j]) {different=true;break;}
      if(different) unique.push(frame);
      index[i]=unique.length-1;
    }
    const pixels=new Uint8Array(unique.length*size);
    unique.forEach((f,i)=>pixels.set(f,i*size));
    self.postMessage({id,episode:{index,age,state,pixels,success:!!success[0]}},[pixels.buffer,index.buffer,age.buffer,state.buffer]);
  } catch(err) {self.postMessage({id,error:err.message});}
};
