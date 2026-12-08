import {type ButtonHTMLAttributes, type ReactNode, forwardRef} from 'react';
import styles from './A2aButton.module.css';

interface A2aButtonProps extends ButtonHTMLAttributes<HTMLButtonElement> {
  icon?: ReactNode;
  label?: ReactNode;
  primary?: boolean;
  selected?: boolean;
}

/** Icon-only buttons need an `aria-label`. Forwards its ref for tooltips. */
export const A2aButton = forwardRef<HTMLButtonElement, A2aButtonProps>(
  (
    {icon, label, primary = false, selected = false, className, ...rest},
    ref,
  ) => {
    const classes = [
      styles.button,
      !label && styles.iconOnly,
      icon && label && styles.withIcon,
      primary && styles.primary,
      selected && styles.selected,
      className,
    ]
      .filter(Boolean)
      .join(' ');
    return (
      <button ref={ref} type="button" className={classes} {...rest}>
        {icon}
        {label}
      </button>
    );
  },
);
