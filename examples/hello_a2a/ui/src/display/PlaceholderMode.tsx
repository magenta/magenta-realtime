import styles from './PlaceholderMode.module.css';

export function PlaceholderMode({name}: {name: string}) {
  return <div className={styles.mode}>{name}</div>;
}
