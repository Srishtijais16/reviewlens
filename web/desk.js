const $ = id => document.getElementById(id);
const images = {};
const previews = {reference:$('refimg'), photo:$('queryimg')};
let config, current, busy=false;
async function request(url,options) {
  const response=await fetch(url,options);
  if(!response.ok){const error=await response.json().catch(()=>({}));throw Error(typeof error.detail==='string'?error.detail:'Unable to complete request.');}
  return response;
}
function node(tag,text,cls) {const el=document.createElement(tag);el.textContent=text;if(cls)el.className=cls;return el;}
function lock(value) {
  busy=value;
  for(const el of document.querySelectorAll('#desk input,#desk select,#desk button,nav button'))el.disabled=value;
}
function evidence(row) {
  current=row;const box=$('evidence');box.replaceChildren();
  if(!row){box.append(node('h3','Awaiting comparison'),node('p','Select an example or upload two images. Compare them to inspect the model scores.'));return;}
  box.append(node('h3',row.suggested),node('p',row.suggested==='Likely match'?'The embedding score meets the benchmark threshold.':'The embedding score falls below the threshold. Inspect the two photos.'));
  for(const [name,value] of [['DINOv2 cosine',row.score],['dHash similarity',row.hash_score]]){
    const metric=node('div',name,'metric');metric.append(node('strong',value.toFixed(3)));
    const rail=node('div','','rail'),bar=node('i','');bar.style.width=(100*Math.max(0,value))+'%';rail.append(bar);metric.append(rail);box.append(metric);
  }
  box.append(node('p','Decision threshold: '+config.results.dinov2.threshold.toFixed(3)+'. Scores measure similarity, not probability.'));
  box.append(node('b',row.decision?'Reviewer: '+row.decision:'Record your decision'));
  const actions=node('div','');box.append(actions);
  for(const verdict of ['Confirmed match','Different product']){
    const button=node('button',verdict,'decision');actions.append(button);
    button.onclick=()=>perform(async()=>{
      await request('/api/reviews/'+row.id+'/decision',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({verdict})});
      evidence({...row,decision:verdict});
    });
  }
}
async function perform(fn) {
  if(busy)return;lock(true);$('status').textContent='';
  try{await fn();}catch(e){$('status').textContent=e.message;}finally{lock(false);}
}
function setImage(side,url,file=null){
  if(images[side]?.file)URL.revokeObjectURL(images[side].url);
  images[side]={url,file};previews[side].src=url;
}
function loadCase(){
  const id=$('example').value;if(!config.cases[id])return;
  for(const side of Object.keys(previews)){setImage(side,'/api/examples/'+id+'/'+side);$(side).value='';}
  $('label').value=config.cases[id];evidence(null);
}
function custom(){ $('example').value=''; }
for(const side of Object.keys(previews))$(side).onchange=()=>{
  const file=$(side).files[0];if(!file)return;
  if(file.size>8000000){$('status').textContent='Each image must be under 8 MB.';return;}
  setImage(side,URL.createObjectURL(file),file);custom();$('label').value='Custom photo pair';evidence(null);
};
$('example').onchange=loadCase;
$('compare').onclick=()=>perform(async()=>{
  $('compare').textContent='Comparing…';
  try {
    const form=new FormData();
    for(const [side,img] of Object.entries(images)) form.append(side,img.file||await (await request(img.url)).blob(),'photo');
    form.append('label',$('label').value);
    const row=await (await request('/api/compare',{method:'POST',body:form})).json();evidence(row);
  } finally {$('compare').textContent='Compare photos →';}
});
async function tab(name){
  $('desk').hidden=name!=='desk';$('history').hidden=name!=='history';
  document.querySelectorAll('[data-tab]').forEach(el=>el.setAttribute('aria-current',el.dataset.tab===name?'page':'false'));
  if(name!=='history')return;
  const list=$('list');list.replaceChildren();
  try{
    const rows=await (await request('/api/history')).json();
    if(!rows.length)list.append(node('p','Your saved comparisons will appear here.'));
    for(const row of rows){
      const entry=node('button','','row');entry.append(node('b',row.label),node('span',(row.decision||row.suggested)+' · '+new Date(row.created).toLocaleString()));
      entry.onclick=async()=>{
        try{const full=await (await request('/api/reviews/'+row.id)).json();await tab('desk');custom();$('label').value=full.label;
        for(const side of Object.keys(previews)){setImage(side,full[side]);$(side).value='';}evidence(full);}
        catch(e){list.append(node('p',e.message));}
      };list.append(entry);
    }
  }catch(e){list.append(node('p',e.message));}
}
document.querySelectorAll('[data-tab]').forEach(el=>el.onclick=()=>tab(el.dataset.tab));
async function start(){
  config=await (await request('/api/settings')).json();
  for(const [key,value] of Object.entries(config.cases))$('example').add(new Option(value,key));
  const customOption=new Option('Custom pair','');customOption.disabled=true;$('example').add(customOption);
  const {tp,fn,fp,tn}=config.results.dinov2.test;
  $('recall').textContent=(100*tp/(tp+fn)).toFixed(1)+'%';$('false').textContent=fp+' / '+(fp+tn);
  loadCase();
}
start().catch(e=>{$('status').textContent=e.message;});
