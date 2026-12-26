"use strict";
const $=id=>document.getElementById(id);
function words(t){return t.toLowerCase().match(/[a-z0-9]+/g)||[]}
function classify(t){
 const data={
 "Account access":["forgot password reset login account","cannot sign in password email","locked account reset credentials"],
 "Billing":["invoice payment charge card","refund incorrect bill payment","subscription charged twice"],
 "Technical issue":["app crashed error loading","website broken page not working","software bug error screen"]};
 const vocab=new Set(Object.values(data).flatMap(a=>a.flatMap(words)));
 const terms=words(t).filter(x=>vocab.has(x));
 if(!terms.length)return {category:null,note:"No familiar terms in the tiny example dataset."};
 const scores=Object.entries(data).map(([label,examples])=>{
 const tokens=examples.flatMap(words),counts={};tokens.forEach(w=>counts[w]=(counts[w]||0)+1);
 return [label,terms.reduce((sum,w)=>sum+Math.log(((counts[w]||0)+1)/(tokens.length+vocab.size)),0)];
 }).sort((a,b)=>b[1]-a[1]);
 return {category:scores[0][0],note:"Predicted by Naive Bayes using synthetic training examples."};
}
function extract(t){
 const find=(r)=>t.match(r)?.[1]?.trim()||null;
 const raw=find(/(?:amount due|amount)\s*:\s*[^\d\n]*([\d,]+(?:\.\d+)?)/i);
 return {invoice_id:find(/invoice\s*:\s*([^\n]+)/i),date:find(/date\s*:\s*(\d{4}-\d{2}-\d{2})/i),amount:raw?Number(raw.replaceAll(",","")):null,currency:find(/currency\s*:\s*([A-Z]{3})/i)?.toUpperCase()||null};
}
function predict(x){
 const rows=[[1,12],[2,19],[3,26],[4,31],[5,39],[6,44]],mean=a=>a.reduce((s,v)=>s+v,0)/a.length;
 const mx=mean(rows.map(r=>r[0])),my=mean(rows.map(r=>r[1]));
 const slope=rows.reduce((s,[a,b])=>s+(a-mx)*(b-my),0)/rows.reduce((s,[a])=>s+(a-mx)**2,0);
 const intercept=my-slope*mx;
 return "Predicted output: "+(slope*x+intercept).toFixed(2)+"\nModel: y = "+slope.toFixed(3)+"x + "+intercept.toFixed(3);
}
function retrieve(q){
 const docs=[["Account access","To reset your password, open Account Settings, select Forgot password, and follow the reset email instructions."],["Refund policy","Refund requests may be submitted within 14 days of purchase through the billing support form. The support team reviews each request."],["Shipping information","Standard shipping takes three to five business days after the order is dispatched. A tracking link is sent by email."]];
 const stop=new Set(["how","do","i","a","an","the","is","to","can","my","of","for","what","when","in","does","are","about"]);
 const search=[...new Set(words(q).filter(w=>!stop.has(w)))];
 const ranked=docs.map(([title,passage])=>({title,passage,score:search.filter(t=>words(title+" "+passage).includes(t)).length})).sort((a,b)=>b.score-a.score);
 return ranked[0].score? "Source: "+ranked[0].title+"\n\n"+ranked[0].passage:"No matching passage found in the example knowledge base.";
}
