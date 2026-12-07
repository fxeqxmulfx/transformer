import 'katex/dist/katex.min.css';
import './styles.css';
import { createKernel } from './kernel/kernel';
import { linkHash, linkLocale, startClock } from './kernel/driver';
import { mountShell } from './ui/shell';

const root = document.getElementById('app');
if (!root) throw new Error('missing #app');

const kernel = createKernel();
linkLocale(kernel);
mountShell(root, kernel);
linkHash(kernel);
startClock(kernel);
