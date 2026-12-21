import React from 'react';
import {createRoot} from 'react-dom/client';
import App from './App';
import Lecture from './Lecture';
import './style.css';
createRoot(document.getElementById('root')!).render(<React.StrictMode>{location.hash==='#lecture'?<Lecture/>:<App/>}</React.StrictMode>);
