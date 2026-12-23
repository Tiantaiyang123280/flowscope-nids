import {defineConfig} from 'vite';
import react from '@vitejs/plugin-react';
import report from '../demo/tcp-detector.json'

const summary = ({rows, macro}: {rows: number; macro: number}) => ({rows, macro})
const courseResults = {
  modelSha: report.modelSha,
  validationRows: report.validationRows,
  fitRows: report.fitRows,
  scores: Object.fromEntries(Object.entries(report.scores).map(([name, result]) => [name, summary(result)])),
  test: summary(report.test),
}
export default defineConfig({define: {__COURSE_RESULTS__: JSON.stringify(courseResults)},plugins:[react()],server:{proxy:{'/api':'http://127.0.0.1:8000'}},build:{chunkSizeWarningLimit:1600}});
