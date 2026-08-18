/**
 * SignBridge AI — Layout Component
 *
 * App shell with navigation header and main content area.
 */

import { Outlet, NavLink } from 'react-router-dom';
import {
  Hand,
  GraduationCap,
  History,
  Settings,
  Info,
  Shield,
} from 'lucide-react';

const NAV_ITEMS = [
  { to: '/', label: 'Translate', icon: Hand },
  { to: '/learn', label: 'Learn', icon: GraduationCap },
  { to: '/history', label: 'History', icon: History },
  { to: '/settings', label: 'Settings', icon: Settings },
  { to: '/about', label: 'About', icon: Info },
];

export default function Layout() {
  return (
    <div className="min-h-screen bg-gradient-to-br from-slate-950 via-slate-900 to-indigo-950 text-white">
      {/* Header */}
      <header className="sticky top-0 z-50 border-b border-white/5 bg-slate-950/80 backdrop-blur-xl">
        <div className="mx-auto flex max-w-7xl items-center justify-between px-4 py-3">
          {/* Logo */}
          <NavLink to="/" className="flex items-center gap-3 group" aria-label="SignBridge AI Home">
            <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-gradient-to-br from-cyan-500 to-indigo-600 shadow-lg shadow-cyan-500/20 transition-transform group-hover:scale-105">
              <Hand className="h-5 w-5 text-white" strokeWidth={2.5} />
            </div>
            <div>
              <h1 className="text-lg font-bold leading-tight tracking-tight">
                SignBridge<span className="text-cyan-400"> AI</span>
              </h1>
              <p className="text-[10px] font-medium tracking-widest text-slate-400 uppercase">
                Indian Sign Language
              </p>
            </div>
          </NavLink>

          {/* Navigation */}
          <nav className="flex items-center gap-1" role="navigation" aria-label="Main navigation">
            {NAV_ITEMS.map(({ to, label, icon: Icon }) => (
              <NavLink
                key={to}
                to={to}
                className={({ isActive }) =>
                  `flex items-center gap-2 rounded-lg px-3 py-2 text-sm font-medium transition-all duration-200 ${
                    isActive
                      ? 'bg-white/10 text-cyan-400 shadow-inner'
                      : 'text-slate-400 hover:bg-white/5 hover:text-white'
                  }`
                }
                aria-label={label}
              >
                <Icon className="h-4 w-4" />
                <span className="hidden sm:inline">{label}</span>
              </NavLink>
            ))}
          </nav>

          {/* Privacy badge */}
          <div className="hidden md:flex items-center gap-1.5 rounded-full bg-emerald-500/10 px-3 py-1.5 text-xs font-medium text-emerald-400">
            <Shield className="h-3 w-3" />
            <span>Local Processing</span>
          </div>
        </div>
      </header>

      {/* Main Content */}
      <main className="mx-auto max-w-7xl px-4 py-6">
        <Outlet />
      </main>
    </div>
  );
}
