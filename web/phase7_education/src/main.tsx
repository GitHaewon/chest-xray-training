import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import { App } from './App';
import './styles.css';
import './dark-sky.css';
import './smoked-glass.css';
import './sage-workbench.css';

const root = document.getElementById('root');
if (!root) throw new Error('React 마운트 요소를 찾을 수 없습니다.');

createRoot(root).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
