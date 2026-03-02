import React from 'react';

interface SectionProps {
  title: string;
  description?: string;
  children: React.ReactNode;
}

export const Section: React.FC<SectionProps> = ({ title, description, children }) => (
  <div className="bg-gray-900/50 border border-gray-800/50 rounded-xl p-5">
    <h3 className="text-base font-semibold text-white mb-1">{title}</h3>
    {description && <p className="text-xs text-gray-500 mb-4">{description}</p>}
    {!description && <div className="mb-3" />}
    <div className="space-y-1 divide-y divide-gray-800/50">{children}</div>
  </div>
);
