const $=id=>document.getElementById(id);
const ids=['task','split','pos','k','baseline'], controls=Object.fromEntries(ids.map(id=>[id,$(id)]));
const delays=[0,50,100,150,200], cadences=[16,24,32], splits={train:[0,11],dev:[12,15],test:[16,19]};
const source='https://huggingface.co/datasets/pmishra3/async-calib-vla-delay';
const initial=new URLSearchParams(location.search);
let catalog, mode=initial.get('view')==='compare'?'compare':'single', generation=0,step=0,max=0,playing=false,clock=0;
let entries=[], workers=[],cache=new Map(),lastSelection='';
const option=(value,label)=>new Option(label,String(value));
function fmtTask(s){return s.replace(/-v3$/,'').replaceAll('-',' ').replace(/^./,c=>c.toUpperCase());}
function positions(){
  const [a,b]=splits[controls.split.value];
  controls.pos.replaceChildren(...Array.from({length:b-a+1},(_,i)=>option(a+i,'Position '+(a+i))));
}
function choose(id,v){if([...controls[id].options].some(o=>o.value===v))controls[id].value=v;}
function buttons(){
  const ready=entries.some(e=>e.data);
  for(const id of ['timeline','play','next','prev']) $(id).disabled=!ready;
  $('prev').disabled=!ready||step===0;$('next').disabled=!ready||step===max;
  $('play').textContent=playing?'Pause':'Play';
}
function pause(){playing=false;cancelAnimationFrame(clock);buttons();}
function play(){
  if(playing){pause();return;}if(step===max)seek(0);
  playing=true;buttons();let prior=performance.now(),carry=0;
  function tick(now){
    carry+=(now-prior)*Number($('speed').value)/12.5;prior=now;
    if(carry>=1){const advance=Math.floor(carry);carry-=advance;seek(step+advance);}
    if(step>=max){pause();return;}clock=requestAnimationFrame(tick);
  }clock=requestAnimationFrame(tick);
}
const frameCache=new WeakMap();
function paint(canvas,data,t){
  const index=data.index[t], prior=frameCache.get(canvas);
  if(prior?.data===data && prior.index===index)return;
  const ctx=canvas.getContext('2d'), img=prior?.img??ctx.createImageData(128,128);
  for(let i=0,j=index*128*128*3;i<img.data.length;i+=4){img.data[i]=data.pixels[j++];img.data[i+1]=data.pixels[j++];img.data[i+2]=data.pixels[j++];img.data[i+3]=255;}
  ctx.putImageData(img,0,0);frameCache.set(canvas,{data,index,img});
}
function chart(data,t){
  const c=$('trace'),ctx=c.getContext('2d'),w=c.width,h=c.height;
  ctx.clearRect(0,0,w,h);ctx.lineWidth=2;ctx.strokeStyle='#427d65';ctx.beginPath();
  const top=Math.max(4,...data.age)+1;
  data.age.forEach((v,i)=>{const x=2+i*(w-4)/Math.max(1,data.age.length-1),y=h-5-v/top*(h-10);if(i===0)ctx.moveTo(x,y);else ctx.lineTo(x,y);});
  ctx.stroke();const x=2+t*(w-4)/Math.max(1,data.age.length-1);ctx.fillStyle='#ad491d';ctx.fillRect(x-1,0,3,h);
}
function seek(value){
  step=Math.max(0,Math.min(max,value));$('timeline').value=step;
  $('step').textContent='Step '+step+' / '+max+' · '+(step*0.0125).toFixed(2)+' s';
  for(const e of entries){
    if(!e.data)continue;
    const t=Math.min(step,e.data.age.length-1), age=e.data.age[t]*12.5;
    paint(e.canvas,e.data,t);
    if(mode==='single'){
      $('age').textContent=age;$('outcome').textContent=e.data.success?'Success':'Failure';
      $('last').textContent='Step '+(e.data.age.length-1);
      chart(e.data,t);
      for(let i=0;i<4;i++)$('states').children[i].lastChild.textContent=e.data.state[t*4+i].toFixed(3);
    }else e.caption.textContent=(e.data.success?'Success':'Failure')+'\n'+age+' ms'+(step>=e.data.age.length?'\nEnded':'');
  }
  buttons();
}
function pathFor(k,b){
  const {split,task,pos}=controls;
  return [split.value,task.value,'pos'+pos.value.padStart(2,'0')+'_k'+k+'_b'+b+'.npz'].join('/');
}
function params(){
  const p=new URLSearchParams();for(const id of ids)p.set(id,controls[id].value);p.set('view',mode);return p;
}
function makeEntry(k,b){
  const path=pathFor(k,b), url=source+'/resolve/'+catalog.revision+'/'+path;
  if(mode==='single')return {k,b,path,url,canvas:$('frame')};
  const tile=document.createElement('button'),canvas=document.createElement('canvas'),caption=document.createElement('span');
  tile.className='tile';tile.setAttribute('aria-label','Inspect '+b+' ms, '+k+' actions');canvas.width=canvas.height=128;
  caption.textContent='Waiting';tile.append(canvas,caption);$('matrix').append(tile);
  tile.onclick=()=>{choose('k',String(k));choose('baseline',String(b));mode='single';refresh();};
  return {k,b,path,url,canvas,caption};
}
function axis(text){const el=document.createElement('div');el.className='axis';el.textContent=text;$('matrix').append(el);}
function update(){
  const ready=entries.filter(e=>e.data).length,failed=entries.filter(e=>e.error);
  max=Math.max(0,...entries.map(e=>e.data?e.data.age.length-1:0));$('timeline').max=max;
  $('status').textContent=failed.length?'Could not load '+failed.length+' recording(s). '+failed[0].error:
    ready===entries.length?(mode==='single'?'Seed '+(20000+Number(controls.pos.value))+' · '+(max+1)+' recorded steps':ready+' recordings loaded · shared simulator step'):
    'Loading '+(mode==='single'?'episode from Hugging Face…':ready+' / 15 recordings…');
  $('retry').hidden=!failed.length;seek(step);
}
function refresh(){
  pause();const version=++generation;workers.forEach(w=>w.terminate());workers=[];
  const selection=[controls.task.value,controls.pos.value,controls.split.value].join('/');
  if(lastSelection!==selection)cache.clear();lastSelection=selection;
  history.replaceState(null,'','?'+params());$('singlePanel').hidden=mode!=='single';$('gridPanel').hidden=mode==='single';
  $('single').setAttribute('aria-pressed',String(mode==='single'));$('compare').setAttribute('aria-pressed',String(mode==='compare'));
  $('title').textContent=fmtTask(controls.task.value);step=0;entries=[];$('matrix').replaceChildren();
  if(mode==='single'){
    const e=makeEntry(+controls.k.value,+controls.baseline.value);entries.push(e);
    $('download').href=e.url;$('filename').textContent=e.path.split('/').pop();
    $('frame').getContext('2d').clearRect(0,0,128,128);frameCache.delete($('frame'));
    $('trace').getContext('2d').clearRect(0,0,640,96);$('age').textContent='—';$('outcome').textContent='Loading';$('last').textContent='—';
    for(const el of $('states').children)el.lastChild.textContent='—';
  }else{
    axis('Delay');cadences.forEach(k=>axis(k+' actions'));
    for(const b of delays){axis(b+' ms');for(const k of cadences)entries.push(makeEntry(k,b));}
  }
  for(const e of entries)e.data=cache.get(e.path);
  const jobs=entries.filter(e=>!e.data);update();
  function start(){
    const e=jobs.shift();if(!e||version!==generation)return;
    if(e.caption)e.caption.textContent='Loading';
    const worker=new Worker('decode.js');workers.push(worker);
    function finish(data,error){
      worker.terminate();workers=workers.filter(w=>w!==worker);if(version!==generation)return;
      if(error){e.error=error;if(e.caption)e.caption.textContent='Load failed';if(mode==='single')$('outcome').textContent='Unavailable';}
      else{e.data=data;cache.set(e.path,data);}
      update();start();
    }
    worker.onmessage=event=>finish(event.data.episode,event.data.error);
    worker.onerror=event=>finish(null,event.message||'Reader unavailable');
    worker.postMessage({url:e.url,id:e.path});
  }start();start();
}
async function init(){
  catalog=await (await fetch('catalog.json')).json();
  controls.task.replaceChildren(...catalog.tasks.map(t=>option(t,fmtTask(t))));
  controls.baseline.replaceChildren(...delays.map(b=>option(b,b+' ms')));
  controls.k.replaceChildren(...cadences.map(k=>option(k,k+' actions')));
  choose('task',initial.get('task')||'button-press-topdown-v3');choose('split',initial.get('split')||'test');positions();
  choose('pos',initial.get('pos')??'18');choose('baseline',initial.get('baseline')??'200');choose('k',initial.get('k')??'24');
  for(const name of ['X','Y','Z','Gripper']){const el=document.createElement('div'),label=document.createElement('small');label.textContent=name;el.append(label,document.createElement('span'));$('states').append(el);}
  for(const id of ids)controls[id].onchange=()=>{if(id==='split')positions();refresh();};
  $('single').onclick=()=>{if(mode!=='single'){mode='single';refresh();}};$('compare').onclick=()=>{if(mode!=='compare'){mode='compare';refresh();}};
  $('timeline').oninput=e=>{pause();seek(Number(e.target.value));};
  $('next').onclick=()=>{pause();seek(step+1);};$('prev').onclick=()=>{pause();seek(step-1);};
  $('play').onclick=play;$('retry').onclick=refresh;refresh();
}
init().catch(err=>{$('status').textContent='Could not open catalog. '+err.message;});
