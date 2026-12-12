import {createServer} from 'node:http';
import {readFile,stat} from 'node:fs/promises';
import {fileURLToPath} from 'node:url';
import path from 'node:path';
const root=fileURLToPath(new URL('.',import.meta.url));
const mime={'.html':'text/html; charset=utf-8','.css':'text/css; charset=utf-8','.js':'text/javascript; charset=utf-8','.mjs':'text/javascript; charset=utf-8','.svg':'image/svg+xml','.wasm':'application/wasm','.task':'application/octet-stream'};
const port=Number(process.env.PORT||4200);
createServer(async(req,res)=>{try {const url=new URL(req.url,'http://localhost');const p=path.resolve(root,'.'+decodeURIComponent(url.pathname==='/'?'/index.html':url.pathname));if(!p.startsWith(root+path.sep)&&!p.startsWith(root.endsWith(path.sep)?root:root+path.sep)){res.writeHead(403).end();return;}if(!(await stat(p)).isFile())throw Error();res.writeHead(200,{'Content-Type':mime[path.extname(p)]||'application/octet-stream','Cache-Control':'no-cache','Cross-Origin-Opener-Policy':'same-origin','Cross-Origin-Embedder-Policy':'require-corp'});res.end(await readFile(p));}catch{res.writeHead(404).end('Not found');}}).listen(port,'0.0.0.0',()=>console.log('Nail AR Lab: http://localhost:'+port));
