import fs from 'node:fs/promises';
import { Workbook, SpreadsheetFile } from '@oai/artifact-tool';
const out = 'D:/MIPE-PoC/outputs/new_material_20261202';
const wb = Workbook.create();
const sheet = wb.worksheets.add('Database');
sheet.getRange('A1:C5').values = [
  ['object_id','encryption_enabled','algorithm'],
  ['DB-01',true,'SM4'],
  ['DB-02',false,null],
  ['DB-03',false,null],
  ['DB-04',true,'AES'],
];
sheet.showGridLines = false;
sheet.getRange('A1:C5').format.font = {name:'Arial',size:11};
sheet.getRange('A1:C5').format.rowHeight = 24;
sheet.getRange('A1:C5').format.verticalAlignment = 'center';
sheet.getRange('A1:C1').format = {fill:'#253858',font:{name:'Arial',size:11,bold:true,color:'#FFFFFF'},horizontalAlignment:'center'};
sheet.getRange('A1:A5').format.columnWidth = 16;
sheet.getRange('B1:B5').format.columnWidth = 25;
sheet.getRange('C1:C5').format.columnWidth = 16;
wb.recalculate();
console.log((await wb.inspect({kind:'table',range:'Database!A1:C5',include:'values,formulas',tableMaxRows:5,tableMaxCols:3})).ndjson);
const preview = await wb.render({sheetName:'Database',range:'A1:C5',scale:2,format:'png'});
await fs.writeFile(`${out}/preview.png`,new Uint8Array(await preview.arrayBuffer()));
await (await SpreadsheetFile.exportXlsx(wb)).save(`${out}/new_database_config.xlsx`);
