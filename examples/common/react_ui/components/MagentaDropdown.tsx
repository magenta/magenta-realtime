/**
 * Copyright 2026 Google LLC
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

import React, {useState} from 'react';
import {Button, Menu} from '@mui/material';
import type {SxProps, Theme} from '@mui/material/styles';
import {KeyboardArrowDown} from '@mui/icons-material';
import styles from './MagentaDropdown.module.css';

interface MagentaDropdownProps {
  /**
   * Shown before the label inside the trigger, uppercased and followed by a
   * colon (e.g. "Model" → "MODEL:"). Names what the dropdown sets.
   */
  prefix?: React.ReactNode;
  /** Content displayed in the trigger button */
  label: React.ReactNode;
  /**
   * Width reserved for the whole dropdown, so neighbours stay put as the
   * label changes. The trigger is as wide as its content within it (spare
   * room falls after the chevron); longer labels end in an ellipsis.
   */
  width: number | string;
  /** Disable the trigger */
  disabled?: boolean;
  /** HTML id for aria wiring */
  id?: string;
  /** Shown inside the trigger before the prefix, e.g. a status indicator */
  startIcon?: React.ReactNode;
  /** Override the default chevron end-icon */
  endIcon?: React.ReactNode;
  /** Extra class name merged onto the trigger button */
  buttonClassName?: string;
  /** Extra sx merged onto the trigger button */
  buttonSx?: SxProps<Theme>;
  /** Extra sx merged onto the Menu's Paper */
  menuSx?: SxProps<Theme>;
  /** Extra class name merged onto the Menu */
  menuClassName?: string;
  /** MenuItem elements rendered inside the popup */
  children: React.ReactNode;
  /** Callback when the dropdown menu is opened or closed */
  onOpenChange?: (open: boolean) => void;
  /**
   * Puts the prefix on its own line above the label, without the colon.
   * `startIcon` isn't laid out for this yet.
   */
  stacked?: boolean;
  /** Opens the menu above the trigger, its bottom edge on the trigger's top. */
  openAbove?: boolean;
}

/**
 * Ghost-style dropdown used across Magenta apps.
 *
 * Renders a transparent trigger button with a chevron that reveals
 * a dark MUI Menu on click.  All styling is baked in — consumers
 * just provide a label and <MenuItem> children.
 */
export function MagentaDropdown({
  prefix,
  label,
  width,
  disabled = false,
  id,
  startIcon,
  endIcon,
  buttonClassName,
  buttonSx = {},
  menuSx = {},
  menuClassName,
  children,
  onOpenChange,
  stacked = false,
  openAbove = false,
}: MagentaDropdownProps) {
  const [anchorEl, setAnchorEl] = useState<null | HTMLElement>(null);
  const [menuFontSize, setMenuFontSize] = useState<string>();
  const open = Boolean(anchorEl);

  const triggerId = id ?? 'magenta-dropdown-button';
  const menuId = `${triggerId}-menu`;

  const handleClick = (event: React.MouseEvent<HTMLButtonElement>) => {
    setAnchorEl(event.currentTarget);
    // The menu is portaled to <body>, so it can't inherit
    // --dropdown-font-size; hand it the trigger's resolved size instead.
    setMenuFontSize(getComputedStyle(event.currentTarget).fontSize);
    onOpenChange?.(true);
  };
  const handleClose = () => {
    setAnchorEl(null);
    onOpenChange?.(false);
  };

  const buttonClasses = [
    styles.button,
    stacked && styles.stacked,
    buttonClassName,
  ].filter(Boolean);

  return (
    <div className={styles.container} style={{width}}>
      <Button
        id={triggerId}
        variant="ghost"
        aria-controls={open ? menuId : undefined}
        aria-haspopup="true"
        aria-expanded={open ? 'true' : undefined}
        onClick={handleClick}
        disabled={disabled}
        startIcon={startIcon}
        className={buttonClasses.join(' ')}
        sx={buttonSx}
      >
        {prefix && <span className={styles.prefix}>{prefix}</span>}
        {/* The chevron lives here rather than in MUI's endIcon slot so it
            stays beside the label when stacked. */}
        <span className={styles.value}>
          <span className={styles.label}>{label}</span>
          <span className={styles.endIcon}>
            {endIcon ?? <KeyboardArrowDown className={styles.chevronIcon} />}
          </span>
        </span>
      </Button>
      <Menu
        id={menuId}
        anchorEl={anchorEl}
        open={open}
        onClose={handleClose}
        {...(openAbove && {
          anchorOrigin: {vertical: 'top', horizontal: 'left'},
          transformOrigin: {vertical: 'bottom', horizontal: 'left'},
        })}
        slotProps={{
          paper: {style: {fontSize: menuFontSize}},
          list: {
            'aria-labelledby': triggerId,
            // Any item click that bubbles up here closes the menu. Items that
            // should keep it open (e.g. a download button) stop propagation.
            onClick: (e: React.MouseEvent) => {
              if ((e.target as HTMLElement).closest('[role="menuitem"]')) {
                handleClose();
              }
            },
          },
        }}
        className={[styles.menu, menuClassName].filter(Boolean).join(' ')}
        sx={menuSx}
      >
        {children}
      </Menu>
    </div>
  );
}
