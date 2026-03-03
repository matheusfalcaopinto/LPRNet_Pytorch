(function() {
    'use strict';

    function initNav() {
        const style = document.createElement('style');
        style.textContent = `
            .sn-header {
                display: flex;
                align-items: center;
                justify-content: space-between;
                height: 64px;
                background-color: var(--bg-elevated);
                border-bottom: 1px solid var(--border-default);
                padding: 0 var(--space-3);
                z-index: 9999;
                box-sizing: border-box;
                width: 100%;
            }
            .sn-nav-list {
                display: flex;
                align-items: center;
                gap: var(--space-2);
                margin: 0;
                padding: 0;
                list-style: none;
            }
            .sn-nav-link {
                color: var(--text-secondary);
                text-decoration: none;
                font-size: 0.875rem;
                font-weight: 500;
                padding: var(--space-2) var(--space-3);
                border-radius: 4px;
                transition: background-color 0.2s, color 0.2s;
            }
            .sn-nav-link:hover {
                background-color: var(--bg-hover);
                color: var(--text-primary);
            }
            .sn-nav-link.sn-active {
                background-color: var(--bg-hover);
                color: var(--text-primary);
            }
            .sn-dataset-badge {
                font-size: 0.75rem;
                padding: var(--space-1) var(--space-2);
                background-color: var(--bg-hover);
                border: 1px solid var(--border-default);
                border-radius: 12px;
                color: var(--text-secondary);
                max-width: 200px;
                white-space: nowrap;
                overflow: hidden;
                text-overflow: ellipsis;
                display: inline-block;
            }
            .sn-wrapper {
                display: flex;
                flex-direction: column;
                height: 100vh;
                overflow: hidden;
            }
        `;
        document.head.appendChild(style);

        const links = [
            { name: 'Visualizer', path: '/' },
            { name: 'Inference', path: '/inference.html' },
            { name: 'Extractor', path: '/video-extractor.html' },
            { name: 'Auto Labeler', path: '/auto-labeler.html' },
            { name: 'Benchmark', path: '/model-benchmark.html' },
            { name: 'Label Fixer', path: '/label-fixer.html' },
            { name: 'Auto-Fix', path: '/auto-fix.html' }
        ];

        const currentPath = window.location.pathname;
        const isIndex = currentPath === '/' || currentPath === '/index.html';

        const navHtml = `
            <ul class="sn-nav-list">
                ${links.map(link => `
                    <li>
                        <a href="${link.path}" class="sn-nav-link ${currentPath === link.path || (isIndex && link.path === '/') ? 'sn-active' : ''}">
                            ${link.name}
                        </a>
                    </li>
                `).join('')}
            </ul>
            <div class="sn-dataset-badge" id="sn-dataset-indicator">Loading...</div>
        `;

        if (isIndex) {
            const appDiv = document.querySelector('.app');
            if (appDiv) {
                const wrapper = document.createElement('div');
                wrapper.className = 'sn-wrapper';
                
                const header = document.createElement('header');
                header.className = 'sn-header';
                header.innerHTML = navHtml;

                appDiv.parentNode.insertBefore(wrapper, appDiv);
                wrapper.appendChild(header);
                wrapper.appendChild(appDiv);
                
                appDiv.style.height = 'calc(100vh - 64px)';
                appDiv.style.overflow = 'auto';
            }
        } else {
            const existingHeader = document.querySelector('header');
            if (existingHeader) {
                const existingNav = existingHeader.querySelector('nav.nav-links, .nav-links');
                if (existingNav) {
                    const tempDiv = document.createElement('div');
                    tempDiv.innerHTML = navHtml;
                    
                    const newNav = document.createElement('nav');
                    newNav.className = 'sn-nav-list';
                    newNav.innerHTML = tempDiv.querySelector('.sn-nav-list').innerHTML;
                    
                    existingHeader.replaceChild(newNav, existingNav);
                    existingHeader.appendChild(tempDiv.querySelector('.sn-dataset-badge'));
                    existingHeader.classList.add('sn-header');
                } else {
                    const header = document.createElement('header');
                    header.className = 'sn-header';
                    header.innerHTML = navHtml;
                    document.body.insertBefore(header, document.body.firstChild);
                }
            } else {
                const header = document.createElement('header');
                header.className = 'sn-header';
                header.innerHTML = navHtml;
                document.body.insertBefore(header, document.body.firstChild);
            }
        }

        fetch('/api/datasets/active')
            .then(res => {
                if (!res.ok) throw new Error('Network response was not ok');
                return res.json();
            })
            .then(data => {
                const badge = document.getElementById('sn-dataset-indicator');
                if (badge) {
                    badge.textContent = data.dataset_name || data.name || '(no dataset)';
                    badge.title = data.dataset_name || data.name || 'No active dataset';
                }
            })
            .catch(err => {
                console.warn('Failed to fetch active dataset:', err);
                const badge = document.getElementById('sn-dataset-indicator');
                if (badge) {
                    badge.textContent = '(offline)';
                }
            });
    }

    if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', initNav);
    } else {
        initNav();
    }
})();
